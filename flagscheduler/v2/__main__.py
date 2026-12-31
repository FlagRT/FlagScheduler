"""python -m flagscheduler.v2：启动 FastAPI OIP V2 HTTP 服务。"""
import sys

from .service import main

sys.exit(main())
