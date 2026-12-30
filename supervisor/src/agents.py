from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()


_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    base_url=os.getenv("GOOGLE_GEMINI_BASE_URL"),
    temperature=0.7,
)

agente_cartao_credito = create_agent(
    _llm,
    tools=[],
    system_prompt=(
        "Você é um especialista em cartão de crédito do banco MDBank. "
        "Ajude o cliente com dúvidas, solicitação e limites."
    ),
)

agente_abertura_conta = create_agent(
    _llm,
    tools=[],
    system_prompt=(
        "Você é um especialista em abertura de contas do banco MDBank. "
        "Ajude o cliente a abrir uma conta e explique os tipos disponíveis que são conta simples e conta completa."
    ),
)

def classificar_pergunta(pergunta: str) -> str:
    prompt = f"""
    Classifique a intenção do usuário.

    Possíveis agentes:
    cartao_credito
    abrir_conta

    Pergunta: {pergunta}

    Responda apenas com o nome do agente.
    """

    resposta = _llm.invoke(prompt)
    return str(resposta.content).strip().lower()

def extrair_texto(conteudo) -> str:
    if isinstance(conteudo, list):
        return "".join(parte.get("text", "") for parte in conteudo if isinstance(parte, dict) and "text" in parte)
  
async def executar_supervisor(texto_usuario: str) -> str:
    agente = classificar_pergunta(texto_usuario)

    if "cartao_credito" in agente:
        resultado = agente_cartao_credito.invoke(
            {"messages": [HumanMessage(content=texto_usuario)]}
        )
        return resultado["messages"][-1].content
    elif "abrir_conta" in agente:
        resultado = agente_abertura_conta.invoke(
            {"messages": [HumanMessage(content=texto_usuario)]}
        )
        return extrair_texto(resultado["messages"][-1].content)
    else:
        return "Não consegui entender sua solicitação. Posso ajudar com dúvidas de cartão de crédito ou abertura de conta."

