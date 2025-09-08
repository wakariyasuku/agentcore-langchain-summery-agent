from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain_aws import ChatBedrock
from langchain.schema import HumanMessage
from botocore.config import Config

app = BedrockAgentCoreApp()

@app.entrypoint
def invoke(payload):
    """Process user input and return a response"""
    content = payload.get("prompt", "Hello")
    audience = payload.get("audience", "初心者")
    
    # タイムアウトを1800秒（15分）に延長
    config = Config(read_timeout=900)
    
    llm = ChatBedrock(
        model_id="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        region_name="us-west-2",
        model_kwargs={"max_tokens": 8192},
        config=config
    )
    
    # 対象読者別カスタマイズ
    prompts = {
        "初心者": "専門用語を避け、基本概念から丁寧に説明",
        "中級者": "実用的な観点で、導入方法や注意点を重視"
    }
    
    style = prompts.get(audience, prompts["初心者"])
    
    prompt = f"""AWS記事を{audience}向けに要約してください。
スタイル: {style}

記事内容: {content}"""
    
    message = HumanMessage(content=prompt)
    result = llm.invoke([message])
    
    return {"result": result.content}

if __name__ == "__main__":
    app.run()