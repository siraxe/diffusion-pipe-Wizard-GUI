"""Training config page.

Façade over:
  - training_config_state   (refs, visibility spec system, family helpers)
  - training_config_handlers (model/trainer change logic)
  - training_config_sections (section builder = get_training_config_page_content)
"""
from .training_config_state import *  # noqa: F401,F403
from .training_config_state import (
    _VIS_CONTAINERS, _VIS_ROWS, _child_key, _compute_show, _convert_bool_value, _row_key_map,
    _should_show_field, _update_field_refs_visibility,
)
from .training_config_handlers import *  # noqa: F401,F403
from .training_config_handlers import (
    _apply_model_defaults, _safe_set_value, set_dataset_blocks,
)
from .training_config_sections import *  # noqa: F401,F403
from .training_config_sections import get_training_config_page_content

