import numpy as np
def tri_from_angles(A, B, C):              # triangle with angles A,B,C (degrees); vertices
    A, B, C = np.radians([A, B, C]); a, b = np.sin(A), np.sin(B)
    return np.array([[0, 0], [np.sin(C), 0], [b*np.cos(A), b*np.sin(A)]])
def reg(k):
    th = np.pi/(2*k) + 2*np.pi*np.arange(k)/k; return np.c_[np.cos(th), np.sin(th)]   # Chebyshev position
def norm(P):
    P = np.array(P, float); P = P - P.mean(0); return P / np.max(np.hypot(P[:, 0], P[:, 1]))
def cr_quad():
    x = np.array([-1.0, -0.35, 0.3, 1.0]); Om = np.polyint(np.poly(x)); y = np.polyval(Om, x); y = (y - y.mean()); return np.c_[x, y * 1.2 / np.ptp(y)]
SHAPES = [
  # key, group, name, vertices
  ('tri-eq',   'Triangles', 'Equilateral',              reg(3)),
  ('tri-iso',  'Triangles', 'Isosceles, acute (40°)',    tri_from_angles(40, 70, 70)),
  ('tri-rti',  'Triangles', 'Right isosceles',           tri_from_angles(90, 45, 45)),
  ('tri-obi',  'Triangles', 'Isosceles, obtuse (120°)',  tri_from_angles(120, 30, 30)),
  ('tri-sca',  'Triangles', 'Scalene, acute (50-60-70)', tri_from_angles(50, 60, 70)),
  ('tri-rts',  'Triangles', 'Right (30-60-90)',          tri_from_angles(90, 30, 60)),
  ('tri-obs',  'Triangles', 'Scalene, obtuse (25-40-115)', tri_from_angles(25, 40, 115)),
  ('quad-sq',  'Quadrilaterals', 'Square',               reg(4)),
  ('quad-rect','Quadrilaterals', 'Rectangle 2:1',        [[-1, -.5], [1, -.5], [1, .5], [-1, .5]]),
  ('quad-rho', 'Quadrilaterals', 'Rhombus (60°)',        [[-1, 0], [0, -np.tan(np.pi/6)], [1, 0], [0, np.tan(np.pi/6)]]),
  ('quad-par', 'Quadrilaterals', 'Parallelogram',        [[-1, -.4], [.5, -.4], [1, .4], [-.5, .4]]),
  ('quad-kite','Quadrilaterals', 'Kite',                 [[0, 1], [-.55, .2], [0, -1], [.55, .2]]),
  ('quad-trap','Quadrilaterals', 'Isosceles trapezoid',  [[-1, -.5], [1, -.5], [.45, .5], [-.45, .5]]),
  ('quad-cr',  'Quadrilaterals', 'Extrema of a quintic', cr_quad()),
  ('quad-gen', 'Quadrilaterals', 'Irregular',            [[-1, -.3], [.6, -.7], [.9, .5], [-.3, .8]]),
  ('reg-5',    'Regular polygons', 'Pentagon',           reg(5)),
  ('reg-6',    'Regular polygons', 'Hexagon',            reg(6)),
]
SHAPES = [(k, g, n, norm(v)) for k, g, n, v in SHAPES]
