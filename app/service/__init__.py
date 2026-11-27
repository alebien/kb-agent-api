"""service 层：一条请求的业务编排，不知道 HTTP、不知道 SSE

- intent：意图打分与转人工闸门
- confidence：回答置信度定档（92 / 78 / 62）
- chat_service：把上面两层串成一条流，产出领域事件
"""