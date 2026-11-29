"""The consent question of the AI-tool server as a macOS dialog (kept out of mcp_server.py, which starts no programs)."""
import subprocess


def ask(name):
    """The same question as a macOS dialog (osascript; the default button is Don't Allow)."""
    text = f'{name} wants to search your files through Juno and read passages from them.'.replace('\\', ' ').replace('"', "'")
    script = (f'display dialog "{text}" with title "Juno" buttons {{"Don\'t Allow", "Allow"}} default button "Don\'t Allow" '
              'with icon caution giving up after 120')
    try:
        out = subprocess.run(['osascript', '-e', script], capture_output=True, text=True, timeout=130)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return False if 'User canceled' in out.stderr else None
    return 'button returned:Allow' in out.stdout
