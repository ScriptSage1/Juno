"""macOS system settings read through the Objective-C runtime with ctypes (nothing added to the build)."""
import ctypes

_runtime = None


def _objc():
    global _runtime
    if _runtime is None:
        objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
        appkit = ctypes.CDLL('/System/Library/Frameworks/AppKit.framework/AppKit')
        objc.objc_getClass.restype, objc.objc_getClass.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
        objc.sel_registerName.restype, objc.sel_registerName.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
        _runtime = (objc, appkit, ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value, {})
    return _runtime


def _send(obj, selector, *args, argtypes=(), restype=ctypes.c_void_p):
    """objc_msgSend with an exact prototype (required on Apple Silicon, where it is not variadic)."""
    objc, _, address, prototypes = _objc()
    key = (restype, tuple(argtypes))
    if key not in prototypes:
        prototypes[key] = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(address)
    return prototypes[key](obj, objc.sel_registerName(selector.encode()), *args)


def _class(name):
    return _objc()[0].objc_getClass(name.encode())


def reduce_motion():
    """System Settings → Accessibility → Display → Reduce motion."""
    try:
        workspace = _send(_class('NSWorkspace'), 'sharedWorkspace')
        return bool(_send(workspace, 'accessibilityDisplayShouldReduceMotion', restype=ctypes.c_bool))
    except Exception:
        return False
