# [AI:BEGIN]
# PA_MCP - Configuration Management (Pydantic Settings)
# [AI:END]

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---- Sub-settings: use BaseModel (not BaseSettings) to avoid "extra" validation issues ----

class DataSourceSettings(BaseModel):
    """Individual data source configuration."""
    rate_limit_rps: int = Field(default=5, description="Max requests per second")
    retry_count: int = Field(default=3, description="Number of retries on failure")
    timeout_seconds: int = Field(default=30, description="API call timeout")
    burst_max: int = Field(default=10, description="Burst capacity for token bucket")


class CircuitBreakerSettings(BaseModel):
    """Circuit breaker configuration for the data source router."""
    failure_threshold: int = Field(default=3, description="Consecutive failures to trip")
    cooldown_seconds: float = Field(default=300.0, description="Cooldown before probe")


class RouterSettings(BaseModel):
    """Multi-source failover router configuration."""
    sources: list[str] = Field(
        default_factory=lambda: ["akshare", "sina", "tencent", "eastmoney"],
        description="Ordered source chain: first = primary, rest = fallbacks",
    )
    circuit: CircuitBreakerSettings = Field(default_factory=CircuitBreakerSettings)


class CacheSettings(BaseModel):
    """Cache layer configuration."""
    backend: Literal["memory", "redis", "none"] = "memory"
    redis_url: str = "redis://localhost:6379"
    default_ttl: int = 300
    realtime_ttl: int = 3
    kline_ttl: int = 21600


class DatabaseSettings(BaseModel):
    """DuckDB database configuration."""
    path: str = "data/pa_mcp.duckdb"
    read_only: bool = False
    shadow_table_swap: bool = True
    # 文件被其他进程占用时的排队等待上限（秒）；0 = 不等待，立即失败
    connect_timeout_seconds: float = 30.0
    # 空闲多久后主动释放 DuckDB 连接（秒）；0 = 永不释放。
    # DuckDB 单文件排他锁：MCP Server 每个会话一个进程，进程长期握着连接时
    # 数据调度器就连读都读不了。空闲释放把锁让出去，下一个操作自动重开。
    idle_release_seconds: float = Field(default=60.0, ge=0.0, le=3600.0)
    # gateway = 单进程 DB 网关（读写可并发，根治"写期间不能读"）；
    # direct  = 各进程直连库文件（旧行为，仅作回退 / 单进程 CLI 用）。
    mode: Literal["gateway", "direct"] = "gateway"
    gateway_startup_timeout_seconds: float = Field(
        default=20.0, ge=1.0, le=120.0)
    # 网关空闲多久自动退出（秒）；0 = 常驻。客户端会在下次请求时自动拉起。
    gateway_idle_shutdown_seconds: float = Field(
        default=0.0, ge=0.0, le=86400.0)


class SchedulerSettings(BaseModel):
    """Cron scheduler configuration."""
    update_time: str = "17:30"
    retry_count: int = 3
    retry_backoff: Literal["linear", "exponential"] = "linear"
    precompute_indicators: bool = True
    precompute_signals: bool = True
    # 日线拉取并发数。串行拉全市场要 30+ 分钟；并发 4-6 配合每源限流
    # （eastmoney 1.2s / ths 0.4s）可到 8-10 分钟。再大会触发数据源封禁
    # —— 正是"跑到一半熔断退出、当天 K 线静默缺失"的成因，别拉满。
    kline_fetch_concurrency: int = Field(default=4, ge=1, le=12)
    # 资金流拉取并发数。东财个股资金流串行实测 2.8s/只，1097 只要 ~50 分钟，
    # 一个人就吃掉整个 cron 窗口（后面的 index/sentiment/sector 永远轮不到）。
    # 并发 4 → 约 13 分钟。适配器本身没有限流，并发由调度器的每源最小间隔约束。
    capital_flow_concurrency: int = Field(default=4, ge=1, le=12)
    # 资金流全局最小请求间隔（秒）。串行时代是 1.2s（≈0.83 req/s）。
    # 并发生效后这个是全局闸：实际吞吐 ≈ 1/interval req/s（并发只用来重叠
    # 网络等待，不提高打向源的请求密度）。0.8s ≈ 1.25 req/s，比历史密度高 50%，
    # 换来 ~3.5x 提速，是封禁风险与耗时的折中。别调到 0.3 以下。
    capital_flow_min_interval: float = Field(default=0.8, ge=0.1, le=5.0)
    # 单阶段墙钟预算（秒）。超过即判超时并继续下一阶段 —— 防止某个阶段
    # （网络卡死/源无限重试）把后续阶段全部饿死。0 = 不限制。
    # 1800s 是"抓真卡死"与"别误杀长阶段"的折中：日常增量各阶段都在 15 分钟内，
    # 而 force_full 的全市场资金流（~65 分钟）会被刻意掐断 —— 那是设计意图，
    # 全量重跑请用 CLI 并把这里调到 0。
    # 注意：这挡不住调用方（MCP 客户端/cron）从外部杀进程，所以阶段顺序
    # 依然按"重要且便宜的先跑"排列，双保险。
    phase_timeout_seconds: int = Field(default=1800, ge=0)


class SentimentSettings(BaseModel):
    """Sentiment analysis configuration."""
    model: str = "bardsai/finance-sentiment-zh-base"
    batch_size: int = 32
    device: str = "cpu"


class LLMSettings(BaseModel):
    """LLM API configuration for Agent layer."""
    provider: Literal["anthropic", "openai"] = "anthropic"
    model_fast: str = "claude-sonnet-5"
    model_deep: str = "claude-opus-5"
    max_tokens_per_analysis: int = 50000
    temperature: float = 0.1


class RiskSettings(BaseModel):
    """Hard RiskGuard configuration — non-bypassable rules."""
    max_single_stock: float = 0.20
    max_sector_exposure: float = 0.40
    max_total_position: float = 0.80
    max_daily_loss: float = 0.03
    max_consecutive_losses: int = 3
    pause_days_after_big_loss: int = 3


class ServerSettings(BaseModel):
    """MCP server configuration."""
    transport: Literal["stdio", "http"] = "stdio"
    http_port: int = 8080
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class QmtSettings(BaseModel):
    """QMT 券商参数（默认关闭，显式配置才启用）。"""
    user_data_path: str = ""
    account_id: str = ""
    enable_live_trading: bool = False


class BrokerSettings(BaseModel):
    """交易执行配置。mode: paper（默认）| qmt。"""
    mode: str = "paper"
    qmt: QmtSettings = Field(default_factory=QmtSettings)


# ---- Root Settings: uses BaseSettings for env var support ----

class Settings(BaseSettings):
    """Root settings aggregating all sub-configs."""

    model_config = SettingsConfigDict(env_prefix="PA_MCP_", env_nested_delimiter="__", extra="allow")

    akshare: DataSourceSettings = Field(default_factory=DataSourceSettings)
    tickflow: DataSourceSettings = Field(default_factory=DataSourceSettings)
    router: RouterSettings = Field(default_factory=RouterSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    scheduler: SchedulerSettings = Field(default_factory=SchedulerSettings)
    sentiment: SentimentSettings = Field(default_factory=SentimentSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    broker: BrokerSettings = Field(default_factory=BrokerSettings)
    broker: BrokerSettings = Field(default_factory=BrokerSettings)

    @classmethod
    def from_yaml(cls, yaml_path: Optional[str] = None) -> "Settings":
        """Load settings from YAML file, with env var overrides."""
        if yaml_path is None:
            yaml_path = os.environ.get("PA_MCP_CONFIG", "config/default.yaml")

        config_data: dict = {}
        yaml_file = Path(yaml_path)
        if yaml_file.exists():
            with open(yaml_file, "r", encoding="utf-8") as f:
                config_data = yaml.safe_load(f) or {}

        # Flatten data_sources section
        if "data_sources" in config_data:
            ds = config_data.pop("data_sources")
            if "akshare" in ds and isinstance(ds["akshare"], dict):
                config_data["akshare"] = ds["akshare"]
            if "tickflow" in ds and isinstance(ds["tickflow"], dict):
                config_data["tickflow"] = ds["tickflow"]
            # Router source chain + circuit breaker
            if "sources" in ds and isinstance(ds["sources"], list):
                config_data["router"] = {"sources": ds["sources"]}
            if "circuit" in ds and isinstance(ds["circuit"], dict):
                router_cfg = dict(config_data.get("router", {}))
                router_cfg["circuit"] = ds["circuit"]
                config_data["router"] = router_cfg

        return cls(**config_data)


# Global settings instance (lazy init)
_settings: Optional[Settings] = None


# 项目根目录（src/pa_mcp/config.py → 项目根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_settings() -> Settings:
    """Get or create global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings.from_yaml()
        # 数据库相对路径 → 基于项目根的绝对路径
        # （避免从不同工作目录启动时连到不同数据库文件，导致数据"丢失"）
        db_path = _settings.database.path
        if db_path and not os.path.isabs(db_path):
            _settings.database.path = str(PROJECT_ROOT / db_path)
    return _settings
