from ipywidgets import Dropdown, ToggleButton

from promoai.dashboard.widget_manager import WidgetManager, make_interactive


class TestWidgetManager(WidgetManager):
    @make_interactive("toggle_test")
    def dummycall(self):
        self.run = 1


def test_init():
    global test_widget_manager

    widget_input = {
        "test_widget": {"widget_type": "Dropdown", "value": 1, "options": [1, 2]},
        "test_widget2": {"widget_type": "Dropdown", "value": 3, "options": [3, 4]},
        "toggle_test": {"widget_type": "ToggleButton"},
    }

    test_widget_manager = TestWidgetManager(widget_input)
    test_widget_manager.load_widgets()


def test_get_widget():
    assert isinstance(test_widget_manager.get_widget("test_widget"), Dropdown)


def test_get_widgets():
    widget_names = ["test_widget", "test_widget2", "toggle_test"]
    output = test_widget_manager.get_widgets(widget_names)
    assert list(output.keys()) == widget_names
    assert isinstance(output["test_widget"], Dropdown)
    assert isinstance(output["test_widget2"], Dropdown)
    assert isinstance(output["toggle_test"], ToggleButton)


def test_get_value():
    assert 1 == test_widget_manager.get_value("test_widget")


def test_get_options():
    assert (1, 2) == test_widget_manager.get_options("test_widget")


def test_update_value():
    test_widget_manager.update_value("test_widget", 2)
    assert 2 == test_widget_manager.get_value("test_widget")


def test_update_options():
    test_widget_manager.update_options("test_widget", [1, 2, 3])
    test_widget_manager.update_value("test_widget", 3)


def test_toggle():
    value_0 = test_widget_manager.get_value("toggle_test")
    test_widget_manager.toggle("toggle_test")
    value_1 = test_widget_manager.get_value("toggle_test")
    assert value_0 != value_1
    test_widget_manager.toggle("toggle_test")
    value_2 = test_widget_manager.get_value("toggle_test")
    assert value_0 == value_2


def test_make_interactive():
    test_widget_manager.dummycall()
    test_widget_manager.run = 0
    test_widget_manager.toggle("toggle_test")
    assert test_widget_manager.run == 1


test_init()
test_make_interactive()

test_init()
