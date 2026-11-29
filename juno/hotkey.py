"""System-wide shortcut: RegisterHotKey on Windows, Carbon's RegisterEventHotKey on macOS. Neither needs administrator
access, and the macOS one needs no Accessibility permission."""
import ctypes
import os
import re
import sys

HOTKEY_ID = 0xD160

def hotkey_parts(text):
    modifiers = {'ctrl': 2, 'alt': 1, 'shift': 4, 'win': 8}
    keys = {'space': 0x20, 'enter': 0x0D, 'tab': 0x09}
    parts = [part.strip().lower() for part in text.split('+')]
    if len(parts) < 2 or any(p not in modifiers for p in parts[:-1]):
        raise ValueError('Use a modifier and key, such as Ctrl+Shift+Space.')
    mask = 0x4000  # MOD_NOREPEAT
    for part in parts[:-1]:
        mask |= modifiers[part]
    key = parts[-1]
    if key in keys:
        code = keys[key]
    elif len(key) == 1 and key.isascii() and key.isalnum():
        code = ord(key.upper())
    elif re.fullmatch(r'f([1-9]|1[0-9]|2[0-4])', key):
        code = 0x70 + int(key[1:]) - 1
    else:
        raise ValueError('Supported keys: Space, Enter, Tab, letters, digits, F1–F24.')
    return mask, code

MAC = sys.platform == 'darwin'
# macOS virtual key codes (ANSI layout). Qt's portable text says Ctrl for the Command key and Meta for the Control key.
MAC_KEYS = {'space': 49, 'enter': 36, 'tab': 48, **dict(zip('asdfhgzxcvbqweryt', (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17))),
            **dict(zip('oiupljknm', (31, 34, 32, 35, 37, 38, 40, 45, 46))),
            **dict(zip('1234567890', (18, 19, 20, 21, 23, 22, 26, 28, 25, 29)))}
MAC_FUNCTION = (122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111, 105, 107, 113, 106, 64, 79, 80, 90)  # F1..F20
MAC_MODIFIERS = {'ctrl': 0x100, 'shift': 0x200, 'alt': 0x800, 'meta': 0x1000, 'win': 0x1000}  # Command, Shift, Option, Control


def mac_hotkey_parts(text):
    parts = [part.strip().lower() for part in text.split('+')]
    if len(parts) < 2 or any(p not in MAC_MODIFIERS for p in parts[:-1]):
        raise ValueError('Use a modifier and key, such as Cmd+Option+Space.')
    mask = 0
    for part in parts[:-1]:
        mask |= MAC_MODIFIERS[part]
    key = parts[-1]
    if key in MAC_KEYS:
        return mask, MAC_KEYS[key]
    if re.fullmatch(r'f([1-9]|1[0-9]|20)', key):
        return mask, MAC_FUNCTION[int(key[1:]) - 1]
    raise ValueError('Supported keys: Space, Enter, Tab, letters, digits, F1–F20.')


def display(text):
    """The shortcut as the user reads it: ⌘⌥Space on macOS, the text itself elsewhere."""
    if not MAC or not text:
        return text
    symbols = {'ctrl': '⌘', 'alt': '⌥', 'shift': '⇧', 'meta': '⌃', 'win': '⌃'}
    parts = text.split('+')
    return ''.join(symbols.get(p.lower(), p) for p in parts[:-1]) + ('fn' if parts[-1].lower() == 'fn' else parts[-1])


MAC_FN_COMMAND = 'Ctrl+Fn'  # Command + fn held together: a shortcut made of modifiers only, so Carbon cannot register it


class _MacHotkey:
    """One Carbon hot key. Carbon delivers it on the main thread, through the application's event queue, which Qt's
    event loop runs; ``callback`` is called there."""
    SIGNATURE = 0x4A554E4F  # 'JUNO'

    class _ID(ctypes.Structure):
        _fields_ = [('signature', ctypes.c_uint32), ('id', ctypes.c_uint32)]

    class _Spec(ctypes.Structure):
        _fields_ = [('eventClass', ctypes.c_uint32), ('eventKind', ctypes.c_uint32)]

    def __init__(self):
        carbon = ctypes.CDLL('/System/Library/Frameworks/Carbon.framework/Carbon')
        carbon.GetApplicationEventTarget.restype = ctypes.c_void_p
        carbon.InstallEventHandler.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                                               ctypes.c_void_p, ctypes.c_void_p]
        carbon.InstallEventHandler.restype = ctypes.c_int32
        carbon.RegisterEventHotKey.argtypes = [ctypes.c_uint32, ctypes.c_uint32, self._ID, ctypes.c_void_p, ctypes.c_uint32,
                                               ctypes.c_void_p]
        carbon.RegisterEventHotKey.restype = ctypes.c_int32
        carbon.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
        carbon.UnregisterEventHotKey.restype = ctypes.c_int32
        self.carbon, self.ref, self.callback = carbon, None, None
        handler_type = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        self._handler = handler_type(self._pressed)  # kept alive: Carbon only holds the address
        spec = self._Spec(0x6B657962, 5)  # 'keyb', kEventHotKeyPressed
        status = carbon.InstallEventHandler(carbon.GetApplicationEventTarget(), ctypes.cast(self._handler, ctypes.c_void_p), 1,
                                            ctypes.byref(spec), None, None)
        if status != 0:
            raise OSError(f'Could not listen for the shortcut (error {status}).')

    def _pressed(self, _call, _event, _data):
        try:
            if self.callback is not None:
                self.callback()
        except Exception:
            pass
        return 0

    def register(self, mask, key):
        ref = ctypes.c_void_p()
        if self.carbon.RegisterEventHotKey(key, mask, self._ID(self.SIGNATURE, 1), self.carbon.GetApplicationEventTarget(), 0,
                                           ctypes.byref(ref)) != 0:
            return False
        self.ref = ref
        return True

    def unregister(self):
        if self.ref is not None:
            self.carbon.UnregisterEventHotKey(self.ref)
            self.ref = None


class _MacFnCommand:
    """Command+fn, pressed together with no other modifier. Modifier-only shortcuts are not hot keys on macOS, so this
    listens to modifier changes through a listen-only event tap, which needs the Input Monitoring permission."""
    FN, COMMAND, OTHERS = 0x800000, 0x100000, 0x20000 | 0x40000 | 0x80000  # fn, Command; Shift, Control, Option

    def __init__(self):
        cg = ctypes.CDLL('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices')
        cf = ctypes.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
        cg.CGEventTapCreate.restype = ctypes.c_void_p
        cg.CGEventTapCreate.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
        cg.CGEventGetFlags.restype = ctypes.c_uint64
        cg.CGEventGetFlags.argtypes = [ctypes.c_void_p]
        cg.CGEventTapEnable.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        cf.CFMachPortCreateRunLoopSource.restype = ctypes.c_void_p
        cf.CFMachPortCreateRunLoopSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
        cf.CFRunLoopGetMain.restype = ctypes.c_void_p
        cf.CFRunLoopAddSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cf.CFRunLoopRemoveSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        self.cg, self.cf, self.callback, self.port, self.source, self.down = cg, cf, None, None, None, False
        callback_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p)
        self._tap = callback_type(self._changed)  # kept alive: the tap only holds the address

    def _changed(self, _proxy, kind, event, _data):
        try:
            if kind == 12:  # kCGEventFlagsChanged
                flags = self.cg.CGEventGetFlags(event)
                both = flags & self.FN and flags & self.COMMAND and not flags & self.OTHERS
                if both and not self.down and self.callback is not None:
                    self.callback()
                self.down = bool(both)
            elif kind in (0xFFFFFFFE, 0xFFFFFFFF) and self.port:  # the system switched the tap off: switch it back on
                self.cg.CGEventTapEnable(self.port, True)
        except Exception:
            pass
        return event

    def register(self):
        if hasattr(self.cg, 'CGRequestListenEventAccess') and not self.cg.CGPreflightListenEventAccess():
            self.cg.CGRequestListenEventAccess()  # asks once; the tap below fails until the user allows it
        port = self.cg.CGEventTapCreate(1, 0, 1, 1 << 12, ctypes.cast(self._tap, ctypes.c_void_p), None)  # session, head, listen only
        if not port:
            return False
        self.port = port
        self.source = self.cf.CFMachPortCreateRunLoopSource(None, port, 0)
        self.mode = ctypes.c_void_p.in_dll(self.cf, 'kCFRunLoopCommonModes')
        self.cf.CFRunLoopAddSource(self.cf.CFRunLoopGetMain(), self.source, self.mode)
        self.cg.CGEventTapEnable(port, True)
        return True

    def unregister(self):
        if self.port:
            self.cg.CGEventTapEnable(self.port, False)
            self.cf.CFRunLoopRemoveSource(self.cf.CFRunLoopGetMain(), self.source, self.mode)
            self.cf.CFRelease(self.source)
            self.cf.CFRelease(self.port)
            self.port = self.source = None
            self.down = False


class GlobalHotkey:
    def __init__(self):
        self.current = ''
        self.on_press = None  # macOS only: Windows delivers the press as a window message (ui_kit.HotkeyFilter)
        self._mac = None
        self._fn = None
    def _register_fn(self, text):
        if self._fn is None:
            self._fn = _MacFnCommand()
        self._fn.callback = lambda: self.on_press() if self.on_press else None
        old = self.current
        self.unregister()
        if not self._fn.register():
            if old:
                self.register(old)
            raise OSError('Command+fn needs the Input Monitoring permission: System Settings → Privacy & Security → '
                          'Input Monitoring → add Juno, then restart Juno.')
        self.current = text
    def _register_mac(self, text):
        if text.lower() == MAC_FN_COMMAND.lower():
            return self._register_fn(text)
        mask, key = mac_hotkey_parts(text)
        if self._mac is None:
            self._mac = _MacHotkey()
        self._mac.callback = lambda: self.on_press() if self.on_press else None
        old = self.current
        self.unregister()
        if not self._mac.register(mask, key):
            if old:
                self._mac.register(*mac_hotkey_parts(old))
                self.current = old
            raise OSError('This shortcut is already in use. Choose another combination.')
        self.current = text
    def register(self, text):
        if MAC:
            return self._register_mac(text)
        mask, key = hotkey_parts(text)
        if os.name != 'nt':
            raise OSError('Global shortcuts require Windows or macOS.')
        old = self.current
        self.unregister()
        if not ctypes.windll.user32.RegisterHotKey(None, HOTKEY_ID, mask, key):
            if old:
                previous = hotkey_parts(old)
                ctypes.windll.user32.RegisterHotKey(None, HOTKEY_ID, *previous)
                self.current = old
            raise OSError('This shortcut is already in use. Choose another combination.')
        self.current = text
    def unregister(self):
        if MAC:
            if self._mac is not None:
                self._mac.unregister()
            if self._fn is not None:
                self._fn.unregister()
        elif os.name == 'nt' and self.current:
            ctypes.windll.user32.UnregisterHotKey(None, HOTKEY_ID)
        self.current = ''
