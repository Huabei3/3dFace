import sys
print(sys.version.split()[0])
for m in ['numpy', 'cv2', 'skimage', 'torch', 'openpyxl', 'pandas', 'scipy']:
    try:
        mod = __import__(m)
        print('%-10s %s' % (m, getattr(mod, '__version__', 'ok')))
    except Exception as e:
        print('%-10s MISSING (%s)' % (m, type(e).__name__))
