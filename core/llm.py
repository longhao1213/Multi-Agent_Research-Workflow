"""LLM AI模型配置类"""
import os

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI


_ollama_model = ChatOllama(model="PetrosStav/gemma3-tools:12b", verbose=True)

_embedding_model_ = OllamaEmbeddings(model="llava")


def get_default_llm() -> BaseChatModel:
    """获取模型对象"""
    return _ollama_model

def get_embedding_model() -> OllamaEmbeddings:
    """获取本地Ollama嵌入模型对象"""
    return _embedding_model_
