import os

from infrastructure_api.config_manager import load_configs
from infrastructure_api.dependency_graph import is_cyclic
from infrastructure_api.task_utils import create_dependency_graph


def test_pipeline_consistency():
    os.environ["CONFIG_PATH"] = ""
    pipeline_config = load_configs("pipelines", extras=False)

    graph = create_dependency_graph(pipeline_config)
    assert not is_cyclic(graph)
