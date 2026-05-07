# Assistente da Base de Conhecimento — Tradein

Chatbot interno que responde perguntas usando os artigos da base de conhecimento do **Movidesk**. Busca os artigos via API, indexa com BM25 e gera respostas com um LLM via OpenRouter.

## Como funciona

1. Na primeira execução, busca todos os artigos publicados da API do Movidesk e salva em cache (`articles_cache.json`).
2. Os artigos são divididos em chunks e indexados com BM25 (busca léxica otimizada para português).
3. A cada pergunta, os chunks mais relevantes são recuperados e enviados como contexto ao LLM.
4. O LLM responde com base **apenas** no conteúdo da base de conhecimento.

## Pré-requisitos

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (gerenciador de pacotes)
- Token da API do Movidesk
- Chave de API do [OpenRouter](https://openrouter.ai)

## Configuração

Crie um arquivo `.env` na raiz do projeto:

```env
MOVEDISK_TOKEN=seu_token_aqui
OPENROUTER_API_KEY=sua_chave_aqui
OPENROUTER_MODEL=nome_do_modelo  # ex: google/gemini-flash-1.5
```

## Instalação e execução

```bash
# Instalar dependências
uv sync

# Rodar a aplicação
uv run streamlit run app.py
```

Acesse em `http://localhost:8501`.

## Atualizar a base de conhecimento

Clique em **"Atualizar base de conhecimento"** na barra lateral. Isso apaga o cache local e rebusca todos os artigos da API.

## Estrutura

```
app.py               # Interface Streamlit (chat + sidebar)
main.py              # Lógica de negócio: API Movidesk, BM25, chain RAG
articles_cache.json  # Cache local dos artigos (gerado automaticamente)
.env                 # Credenciais (não versionado)
```
