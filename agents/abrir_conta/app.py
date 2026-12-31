from fastapi import FastAPI, Request, HTTPException
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    base_url=os.getenv("GOOGLE_GEMINI_BASE_URL"),
    temperature=0.7,
)

app = FastAPI()

agente_abertura_conta = create_agent(
    _llm,
    tools=[],
    system_prompt=(
        "Você é um especialista em abertura de contas do banco MDBank. "
        "Ajude o cliente a abrir uma conta e explique os tipos disponíveis que são conta simples e conta completa."
    ),
)

def extrair_texto(conteudo) -> str:
    if isinstance(conteudo, list):
        return "".join(parte.get("text", "") for parte in conteudo if isinstance(parte, dict) and "text" in parte)

class AbrirContaRequest(BaseModel):
    message: str

@app.post("/send")
async def consultar(request: AbrirContaRequest):
    mensagem = request.message
    if not mensagem:
        raise HTTPException(
            status_code=400, detail="Campo 'message' obrigatório"
        )

        try:
            resultado = agente_abertura_conta.invoke(
                {"messages": [HumanMessage(content=mensagem)]}
            )
            mensagem_ia = extrair_texto(resultado["messages"][-1])
            return {"resposta": mensagem_ia.content}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def health():
    return {"status": "ok"}
