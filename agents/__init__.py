from typing import Type
from dotenv import load_dotenv

from .agent import Agent, Playback
from .recorder import Recorder
from .swarm import Swarm
from .my_agent import MyAgent
from .sigilsearch_agent import SigilSearchAgent

load_dotenv()

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
    "myagent": MyAgent,
    "sigilsearch": SigilSearchAgent,
}

for rec in Recorder.list():
    AVAILABLE_AGENTS[rec] = Playback

__all__ = [
    "Swarm",
    "Agent",
    "Recorder",
    "Playback",
    "AVAILABLE_AGENTS",
    "MyAgent",
    "SigilSearchAgent",
]
