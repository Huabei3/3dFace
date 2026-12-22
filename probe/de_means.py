import numpy as np
from skimage.color import deltaE_ciede2000, deltaE_cie76

A = np.array([62.00, 14.00, 18.00])      # labA[m224].mean(0)  = T（构造使然）
B = np.array([65.95, 11.94, 16.23])      # labB[m224].mean(0)
print('dE76(meanA, meanB)  = %.2f' % deltaE_cie76(A.reshape(1, 1, 3), B.reshape(1, 1, 3))[0, 0])
print('dE00(meanA, meanB)  = %.2f' % deltaE_ciede2000(A.reshape(1, 1, 3), B.reshape(1, 1, 3))[0, 0])
print('逐像素 dE00 mean = 5.95  /  median = 2.72  -> 差额中"整体偏色"占比 = %.0f%%'
      % (100 * deltaE_ciede2000(A.reshape(1, 1, 3), B.reshape(1, 1, 3))[0, 0] / 5.95))
