"""What the agent's action numbers mean.

The agent picks a number; ViZDoom wants one value per button. ViZDoom's wrapper
numbers the choices as if the buttons were binary digits with the first button
as the highest one. So with one button at a time, 0 is nothing and 1 is the
*last* button. Look numbers up here rather than working them out.
"""

NO_BUTTON = ""


def _button_names(env) -> list[str]:
    return [button.name for button in env.unwrapped.game.get_available_buttons()]


def action_names(env) -> list[str]:
    """The button pressed by each action number; NO_BUTTON for none."""
    buttons = _button_names(env)
    return [
        "+".join(name for name, pressed in zip(buttons, row) if pressed) or NO_BUTTON
        for row in env.unwrapped.button_map
    ]


def press(env, *names: str) -> list[float]:
    """The button values for pressing names together, for game.make_action()."""
    return [float(button in names) for button in _button_names(env)]
