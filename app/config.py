"""环境变量集中读取，其他地方不直接碰 os.environ

可调项（模型、数据目录、检索阈值）全部收进 Settings，
改配置只改 .env 或系统环境变量，代码里不再散落 os.getenv。
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 读取仓库根目录的 .env；不存在时静默跳过，方便生产环境直接用系统环境变量
load_dotenv()

# 仓库根目录：本文件位于 app/config.py，向上一级即 kb-agent-api/
BASE_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """一次进程生命周期内不变的配置快照，frozen 防止运行时被悄悄改掉"""

    app_env: str
    data_dir: Path
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    deepseek_thinking: str
    # 默认召回条数：事件契约里写 top_k=5，实际按 3 跑；这个冲突留到单独一天改，今天只做收口
    default_top_k: int
    # 相对门槛：低于最高分这个比例的命中一律丢弃（BM25 原始分无上界，绝对阈值调不出来）
    relative_threshold: float

    def require_api_key(self) -> str:
        """取 key，缺失时给出可操作的错误而不是 401 玄学"""
        if not self.deepseek_api_key:
            raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在 kb-agent-api/.env 中配置")
        return self.deepseek_api_key


def load_settings() -> Settings:
    """从环境变量装载一次配置；测试要换配置时可以直接构造 Settings，不必改环境"""
    return Settings(
        app_env=os.getenv("APP_ENV", "dev"),
        # 数据目录可被 DATA_DIR 覆盖，测试靠它把工单库指到临时目录，避免污染本机数据
        # 用 or 而不是默认值：.env.example 里写的是空字符串，空也该回落成仓库内 data/
        data_dir=Path(os.getenv("DATA_DIR") or BASE_DIR / "data"),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        # 思考模式：disabled 首字更快更省，enabled 适合多条件推理；D16 用评测集对比后再定默认值
        deepseek_thinking=os.getenv("DEEPSEEK_THINKING", "disabled"),
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "3")),
        relative_threshold=float(os.getenv("RELATIVE_THRESHOLD", "0.4")),
    )


# 进程级单例：模块导入时读一次，之后全项目共用
settings = load_settings()