from abc import ABC
from functools import wraps
from typing import Union

import ipywidgets
from infrastructure_api.config_manager import Config
from ipywidgets import Widget, interactive_output


class WidgetManager(ABC):
    """
    Abstract class to manages widgets and data is updated by callbacks
    """

    def __init__(self, widget_input: Config) -> None:
        self.widgets_to_make_numeric: list[str] = []
        self.widget_input = widget_input
        self.load_widgets()

    def load_widgets(self) -> None:
        """
        Initialise all widgets as specified from the config file
        """
        self.widgets: dict[str, Widget] = {
            widget_name: self.init_widget_class(widget_name, arguments)
            for widget_name, arguments in self.widget_input.items()
        }

    def init_widget_class(self, widget_name: str, arguments: dict) -> Widget:
        """
        Initialize widget by widget sas specified in the config file
        """
        try:
            widget_class = getattr(ipywidgets, arguments["widget_type"])
            extra_arguments: dict = {}

            # default arguments formatted as expected in ipywidgets
            if "description" not in arguments.keys():
                # default description is name
                extra_arguments |= {"description": widget_name.replace("_", " ").title()}
            if "ensure_options" not in arguments.keys():
                # by default we want to ensure options in dropdowns
                extra_arguments |= {"ensure_options": True}
            if "disabled" not in arguments.keys():
                # by default widgets are not disabled
                extra_arguments |= {"disabled": False}

            if "bold_description" in arguments.keys():
                if "description" in arguments.keys():
                    arguments["description"] = f"<b>{arguments['description']}</b>"
                else:
                    extra_arguments["description"] = f"<b>{extra_arguments['description']}</b>"

                extra_arguments["description_allow_html"] = True

            # ipywidgets require combobox to be string, so we convert to string
            # but needs to keep track that every time we return a value, we convert it back to numeric
            if (arguments["widget_type"] == "Combobox") and (type(arguments["value"]) in [float, int]):
                arguments["value"] = str(arguments["value"])
                arguments["options"] = [str(option) for option in arguments["options"]]
                self.widgets_to_make_numeric.append(widget_name)

            output = widget_class(**arguments, **extra_arguments)

        except Exception:
            raise Exception(f"Failed to initialise {widget_name}")

        return output

    def reload_default(self, widget_name: str) -> None:
        """
        Disregard all current user input and restore default value
        """
        if "value" in (current_configs := self.widget_input[widget_name]):
            value = current_configs["value"]
        elif isinstance(self.get_value(widget_name), tuple):
            value = ()
        elif "" in self.get_options(widget_name):
            value = ""
        else:
            raise NotImplementedError
        self.update_value(widget_name, value)

    def get_widgets(self, names: list[str]) -> dict[str, Widget]:
        """
        Returns dict of all widgets by name
        """
        return {widget_name: widget for widget_name, widget in self.widgets.items() if widget_name in names}

    def get_widget(self, name: str) -> Widget:
        """
        Returns single widget
        """
        return self.widgets[name]

    def toggle(self, name: str) -> None:
        """
        Toggle boolean widget from True to False or vice versa
        """
        value = self.get_value(name)
        if not isinstance(value, bool):
            raise ValueError("Can't toggle non boolean")
        self.update_value(name, not value)

    def get_value(self, name: str):
        """
        Get value of widget
        """
        value = self.widgets[name].value

        # special treatment for combobox
        if name in self.widgets_to_make_numeric:
            value = float(value)

        return value

    def get_options(self, name: str):
        """
        Returns all options for a widget such as dropdown or combobox as list
        """
        options = self.widgets[name].options
        if name in self.widgets_to_make_numeric:
            options = [float(option) for option in options]
        return options

    def update_value(self, name: str, value) -> None:
        """
        Update value of widget by name
        """
        if name in self.widgets_to_make_numeric:
            self.widgets[name].value = str(value)
        else:
            self.widgets[name].value = value

    def update_options(self, name: str, options) -> None:
        """
        Update options of widget by name
        """
        if name in self.widgets_to_make_numeric:
            self.widgets[name].options = tuple([str(option) for option in options])
        else:
            self.widgets[name].options = tuple(options)

    def get_all_values(self, lowercase: bool = True):
        """
        Get values of all widgets, possible by letting name by lowercase (to be easily passed to function as kwargs)
        """

        def _format_name(name):
            return name.lower() if lowercase else name

        return {_format_name(widget_name): self.get_value(widget_name) for widget_name in self.widgets}


def make_interactive(widgets: Union[list, str]):
    """
    This is used as a decorator to make a method interactive
    The function will be updated whenever the widgets specified as arguments are changed
    The reason for the complex implementation is twofolds:
        1) Databricks interactive_output does not natively apply to methods
        2) We want to separate:
            i) What makes the function interactive
            ii) What the function has access to
    """

    def wrapper(method):
        """
        Wrapper function is a higher-order returning, inner, which is used as the decorated method
        Purpose of wrapper is to retain access to attributed and methods of the class we are passing
        """

        @wraps(method)
        def inner(self, *args, **kwargs):
            """
            Standard python decorator syntax
            """

            def call(*call_args, **call_kwargs):
                """
                Call args and call kwargs are not passed to the method
                Instead they are accepting to widgets that are passed to interactive output
                Interactive output is the databricks way of saying that the function is interactive
                """
                return method(self, *args, **kwargs)

            return interactive_output(call, self.get_widgets(widgets))

        return inner

    return wrapper
