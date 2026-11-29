"""See-through panel on macOS: the system's own blur (NSVisualEffectView) behind Juno's translucent window.

Windows builds its glass from screen captures (juno.glass). A Mac does the same thing natively: an
NSVisualEffectView placed under Qt's view blurs whatever is behind the window, with no capture and no permission.
Talks to AppKit through the Objective-C runtime with ctypes, so nothing is added to the build."""
import ctypes
import logging
import sys

log = logging.getLogger('juno')

NS_WINDOW_BELOW = -1
MATERIAL_POPOVER = 6  # follows the view's appearance: light or dark
BLENDING_BEHIND_WINDOW = 0
STATE_ACTIVE = 1
RESIZE_STRETCH = 1


class _Rect(ctypes.Structure):
    _fields_ = [('x', ctypes.c_double), ('y', ctypes.c_double), ('w', ctypes.c_double), ('h', ctypes.c_double)]


class _Size(ctypes.Structure):
    _fields_ = [('w', ctypes.c_double), ('h', ctypes.c_double)]


class _Insets(ctypes.Structure):
    _fields_ = [('top', ctypes.c_double), ('left', ctypes.c_double), ('bottom', ctypes.c_double), ('right', ctypes.c_double)]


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


def _mask(radius):
    """A stretchable black rounded rectangle: the effect view's mask, which rounds the blur's corners."""
    side = 2 * radius + 1
    image = _send(_send(_class('NSImage'), 'alloc'), 'initWithSize:', _Size(side, side), argtypes=(_Size,))
    _send(image, 'lockFocus')
    _send(_send(_class('NSColor'), 'blackColor'), 'set')
    path = _send(_class('NSBezierPath'), 'bezierPathWithRoundedRect:xRadius:yRadius:', _Rect(0, 0, side, side),
                 ctypes.c_double(radius), ctypes.c_double(radius), argtypes=(_Rect, ctypes.c_double, ctypes.c_double))
    _send(path, 'fill')
    _send(image, 'unlockFocus')
    _send(image, 'setCapInsets:', _Insets(radius, radius, radius, radius), argtypes=(_Insets,))
    _send(image, 'setResizingMode:', RESIZE_STRETCH, argtypes=(ctypes.c_long,))
    return image


class Backdrop:
    """The blur under a Qt window's panel. ``view``: the window's NSView (QWidget.winId()); ``radius``: its corners."""

    def __init__(self, view, radius):
        self.qt_view = ctypes.c_void_p(view)
        self.view = None
        self.visible = False
        self.theme = None
        effect = _send(_send(_class('NSVisualEffectView'), 'alloc'), 'initWithFrame:', _Rect(0, 0, 1, 1), argtypes=(_Rect,))
        for selector, value in (('setMaterial:', MATERIAL_POPOVER), ('setBlendingMode:', BLENDING_BEHIND_WINDOW),
                                ('setState:', STATE_ACTIVE)):
            _send(effect, selector, value, argtypes=(ctypes.c_long,))
        _send(effect, 'setMaskImage:', _mask(radius), argtypes=(ctypes.c_void_p,))
        _send(effect, 'setHidden:', True, argtypes=(ctypes.c_bool,))
        superview = _send(self.qt_view, 'superview')
        if not superview:
            raise RuntimeError('the window has no superview yet')
        _send(superview, 'addSubview:positioned:relativeTo:', effect, NS_WINDOW_BELOW, self.qt_view,
              argtypes=(ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p))
        _send(effect, 'release')  # the superview keeps it
        self.view = effect

    def set_rect(self, x, y, width, height):
        """The blurred rectangle, in Cocoa coordinates of the window (origin at the bottom-left)."""
        _send(self.view, 'setFrame:', _Rect(x, y, width, height), argtypes=(_Rect,))

    def set_visible(self, visible):
        if visible != self.visible:
            self.visible = visible
            _send(self.view, 'setHidden:', not visible, argtypes=(ctypes.c_bool,))

    def set_theme(self, theme):
        """'dark' or 'light': the material's tint matches the panel's theme, not the system's."""
        if theme == self.theme:
            return
        self.theme = theme
        _, appkit, _, _ = _objc()
        name = ctypes.c_void_p.in_dll(appkit, 'NSAppearanceNameDarkAqua' if theme == 'dark' else 'NSAppearanceNameAqua')
        appearance = _send(_class('NSAppearance'), 'appearanceNamed:', name, argtypes=(ctypes.c_void_p,))
        _send(self.view, 'setAppearance:', appearance, argtypes=(ctypes.c_void_p,))


def reduce_motion():
    """System Settings → Accessibility → Display → Reduce motion."""
    try:
        workspace = _send(_class('NSWorkspace'), 'sharedWorkspace')
        return bool(_send(workspace, 'accessibilityDisplayShouldReduceMotion', restype=ctypes.c_bool))
    except Exception:
        return False


def create(view, radius):
    """A Backdrop, or None where there is none (not a Mac, or AppKit refused)."""
    if sys.platform != 'darwin':
        return None
    try:
        return Backdrop(view, radius)
    except Exception as error:
        log.warning('macOS see-through panel unavailable: %r', error)
        return None
