"""Starting point for the desktop UI. Run this file to open the window.

    .venv\\Scripts\\python.exe train_ui.py

The code behind the window lives in three files:

    ui_window.py   what the window looks like: buttons, fields, log pane
    ui_actions.py  what happens when a button is clicked
    levels.py      the levels: scripts, model paths, descriptions, rewards
"""

from ui_window import TrainingLauncher

if __name__ == "__main__":
    TrainingLauncher().mainloop()
