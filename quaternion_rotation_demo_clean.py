import numpy as np
import matplotlib.pyplot as plt
import matplotlib.widgets as mwidgets
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D

def normalize(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else v

def quat_mult(p, q):
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw,
    ])

def quat_conj(r):
    return np.array([r[0], -r[1], -r[2], -r[3]])

def rotation_quaternion(u, theta):
    n = normalize(u)
    return np.array([np.cos(theta / 2), *(np.sin(theta / 2) * n)])

def rotate(x, r):
    x_pure = np.array([0.0, *x])
    return quat_mult(quat_mult(r, x_pure), quat_conj(r))[1:]

def pure_lorentz_transformation(x0, x, v, phi):
    ch    = np.cosh(phi)
    sh    = np.sinh(phi)
    x_par = np.dot(v, x)

    x0_new = ch * x0 + sh * x_par
    x_new  = x + ((ch - 1) * x_par + sh * x0) * v
    return x0_new, x_new

fig = plt.figure(figsize=(14, 10), facecolor='#fafafa')
try:
    fig.canvas.manager.set_window_title(
        'Obrót SO(3) i przekształcenie Lorentza - Demo')
except AttributeError:
    pass

ax_3d   = fig.add_axes([0.44, 0.48, 0.54, 0.49], projection='3d')
ax_mink = fig.add_axes([0.44, 0.04, 0.54, 0.41])

ax_rot_fml  = fig.add_axes([0.02, 0.30, 0.40, 0.27])
ax_mink_fml = fig.add_axes([0.02, 0.01, 0.40, 0.26])
for ax in [ax_rot_fml, ax_mink_fml]:
    ax.axis('off')
ax_rot_fml.set_facecolor('#f4f6f8')
ax_mink_fml.set_facecolor('#f0f5f0')

fig.add_axes([0.022, 0.31, 0.006, 0.25]).set(facecolor='#4a7cc7', xticks=[], yticks=[])
fig.add_axes([0.022, 0.02, 0.006, 0.24]).set(facecolor='#3a9c6c', xticks=[], yticks=[])

fig.text(0.03, 0.968, 'Wektor do obrotu [x]', fontsize=11, fontweight='bold', color='#222')
fig.text(0.03, 0.892, 'Oś obrotu [u] / Kierunek przekształcenia [v]', fontsize=11, fontweight='bold', color='#222')
fig.text(0.03, 0.816, 'Kąt obrotu [θ]', fontsize=11, fontweight='bold', color='#222')
fig.text(0.03, 0.714, 'Składowa czasowa [x⁰]', fontsize=11, fontweight='bold', color='#222')
fig.text(0.03, 0.640, 'Pospieszność [φ]', fontsize=11, fontweight='bold', color='#222')

fig.add_artist(Line2D([0.04, 0.405], [0.739, 0.739],
               transform=fig.transFigure, color='#bbbbbb', linewidth=1.0))

_tb_lefts = [0.062, 0.172, 0.282]
for col, lbl in enumerate(['x₁:', 'x₂:', 'x₃:']):
    fig.text(_tb_lefts[col] - 0.007, 0.940, lbl, fontsize=9, color='#555', ha='right', va='center')
for col, lbl in enumerate(['u₁:', 'u₂:', 'u₃:']):
    fig.text(_tb_lefts[col] - 0.007, 0.864, lbl, fontsize=9, color='#555', ha='right', va='center')

_tb_w, _tb_h = 0.085, 0.036

def _make_tb(left, bottom, initial):
    ax = fig.add_axes([left, bottom, _tb_w, _tb_h])
    return mwidgets.TextBox(ax, '', initial=initial, textalignment='center')

tb_x1 = _make_tb(0.062, 0.922, '1.0')
tb_x2 = _make_tb(0.172, 0.922, '0.0')
tb_x3 = _make_tb(0.282, 0.922, '0.0')

tb_u1 = _make_tb(0.062, 0.846, '0.0')
tb_u2 = _make_tb(0.172, 0.846, '0.0')
tb_u3 = _make_tb(0.282, 0.846, '1.0')

fig.text(0.055, 0.686, 'x⁰:', fontsize=9, color='#555', ha='right', va='center')
tb_x0 = _make_tb(0.062, 0.668, '1.0')

ax_sl_theta = fig.add_axes([0.06, 0.779, 0.36, 0.025])
sl_theta = mwidgets.Slider(ax_sl_theta, '', valmin=0.0, valmax=360.0,
                           valinit=0.0, valstep=1.0,
                           color='#4a7cc7', track_color='#d0daea')
fig.text(0.06,  0.759, '0°',   fontsize=8, color='#666', ha='left')
fig.text(0.421, 0.759, '360°', fontsize=8, color='#666', ha='right')

ax_sl_phi = fig.add_axes([0.06, 0.603, 0.36, 0.025])
sl_phi = mwidgets.Slider(ax_sl_phi, '', valmin=0.0, valmax=3.0,
                         valinit=0.0, valstep=0.05,
                         color='#3a9c6c', track_color='#b8d8c0')
fig.text(0.06,  0.585, '0',   fontsize=8, color='#666', ha='left')
fig.text(0.421, 0.585, '3.0', fontsize=8, color='#666', ha='right')

def update(val=None):
    try:
        x = np.array([float(tb_x1.text), float(tb_x2.text), float(tb_x3.text)])
        u_raw = np.array([float(tb_u1.text), float(tb_u2.text), float(tb_u3.text)])
        x0 = float(tb_x0.text)
    except ValueError:
        return

    if np.linalg.norm(x) < 1e-12 or np.linalg.norm(u_raw) < 1e-12:
        return

    theta_deg = float(sl_theta.val)
    phi       = float(sl_phi.val)

    u = normalize(u_raw)
    v = u

    theta = np.radians(theta_deg)
    r     = rotation_quaternion(u, theta)
    x_rot = rotate(x, r)

    x0_new, x_new = pure_lorentz_transformation(x0, x, v, phi)

    ax_3d.cla()
    lim = max(np.linalg.norm(x), 1.0) * 1.4
    ax_3d.set_xlim(-lim, lim); ax_3d.set_ylim(-lim, lim); ax_3d.set_zlim(-lim, lim)
    ax_3d.set_xlabel('x₁'); ax_3d.set_ylabel('x₂'); ax_3d.set_zlabel('x₃')
    ax_3d.grid(True, alpha=0.25)

    def arrow3(tip, color, label, lw=2.5, ls='-', alpha=1.0):
        ax_3d.quiver(0, 0, 0, *tip, color=color, arrow_length_ratio=0.12,
                     linewidth=lw, linestyle=ls, alpha=alpha, label=label)

    traj = np.array([rotate(x, rotation_quaternion(u, t))
                     for t in np.linspace(0, 2 * np.pi, 200)])
    ax_3d.plot(*traj.T, color='#bbbbbb', lw=1.0, ls='--', alpha=0.55,
               label='trajektoria (360°)')

    arrow3(u * lim * 0.85, '#888888', 'oś u', lw=1.5, ls='--', alpha=0.6)
    arrow3(x, '#5b9bd5', 'x [oryginalny]', alpha=0.35)

    if abs(theta_deg) > 0.5:
        arc = np.array([rotate(x, rotation_quaternion(u, t))
                        for t in np.linspace(0, theta, max(60, int(abs(theta_deg))))])
        ax_3d.plot(*arc.T, color='#d9534f', lw=2.0, ls='--', alpha=0.6, label='łuk')

    arrow3(x_rot, '#d9534f', "x' [obrócony]", lw=3.0)

    ax_3d.set_title(
        'θ = %.1f°   |r| = %.6f   |x\'| = %.4f' % (
            theta_deg, np.linalg.norm(r), np.linalg.norm(x_rot)),
        fontsize=9, fontweight='bold', pad=4)
    ax_3d.legend(loc='upper left', fontsize=7)

    ax_mink.cla()

    x_par0 = np.dot(v, x)
    x_par  = np.dot(v, x_new)
    s_sq   = x0**2 - np.dot(x, x)

    phi_r  = np.linspace(-3.5, 3.5, 400)
    x0_hyp = x0      * np.cosh(phi_r) + x_par0 * np.sinh(phi_r)
    xp_hyp = x_par0  * np.cosh(phi_r) + x0     * np.sinh(phi_r)
    ax_mink.plot(xp_hyp, x0_hyp, color='#bbbbbb', lw=1.5, ls='--',
                 alpha=0.65, label='trajektoria')

    lim_m = max(abs(x0_new), abs(x_par), abs(x0), abs(x_par0), 1.0) * 1.6
    ax_mink.plot([-lim_m, lim_m], [-lim_m, lim_m],
                 color='#d4a800', lw=0.9, ls=':', alpha=0.7, label='stożek świetlny')
    ax_mink.plot([-lim_m, lim_m], [lim_m, -lim_m],
                 color='#d4a800', lw=0.9, ls=':', alpha=0.7)

    ax_mink.plot(x_par0, x0, 'o', color='#5b9bd5', ms=9, zorder=5, label='X [oryginalny]')
    ax_mink.plot(x_par, x0_new, 'o', color='#d9534f', ms=9, zorder=5, label="X' [po przekształceniu]")
    ax_mink.axhline(0, color='#aaa', lw=0.5)
    ax_mink.axvline(0, color='#aaa', lw=0.5)

    ax_mink.set_xlim(-lim_m, lim_m); ax_mink.set_ylim(-lim_m, lim_m)
    ax_mink.set_xlabel('v·x   [składowa przestrzenna wzdłuż v]', fontsize=9)
    ax_mink.set_ylabel('x⁰   [składowa czasowa]', fontsize=9)
    ax_mink.set_title(
        'φ = %.2f   β = tanhφ ≈ %.4f   '
        's² = (x⁰)²−|x|² = %.4f' % (phi, np.tanh(phi), s_sq),
        fontsize=9, fontweight='bold')
    ax_mink.grid(True, alpha=0.25)
    ax_mink.legend(loc='upper right', fontsize=7)

    ax_rot_fml.cla()
    ax_rot_fml.axis('off')
    ax_rot_fml.set_facecolor('#f4f6f8')

    rw, rx_c, ry_c, rz_c = r
    u1, u2, u3 = u
    x1, x2, x3 = x
    x1r, x2r, x3r = x_rot
    half_deg = theta_deg / 2

    def pm(val): return '+' if val >= 0 else '-'
    def fa(val): return '%.4f' % abs(val)

    s_gen = (r'$r = \cos\!\left(\frac{\theta}{2}\right)'
             r' + \mathbf{u}\sin\!\left(\frac{\theta}{2}\right)$')
    s_sw  = r"$x' = r\,x\,r_c$"

    s_sub = (r'$r = \cos(' + '%.1f' % half_deg + r'^\circ)'
             + r' + \sin(' + '%.1f' % half_deg + r'^\circ)\left('
             + '%.3f' % u1 + r'\,\mathbf{i} + '
             + '%.3f' % u2 + r'\,\mathbf{j} + '
             + '%.3f' % u3 + r'\,\mathbf{k}\right) =$')
    s_num = (r'$\quad = ' + '%.4f' % rw
             + ' ' + pm(rx_c) + ' ' + fa(rx_c) + r'\,\mathbf{i}'
             + ' ' + pm(ry_c) + ' ' + fa(ry_c) + r'\,\mathbf{j}'
             + ' ' + pm(rz_c) + ' ' + fa(rz_c) + r'\,\mathbf{k}$')

    Tr  = ax_rot_fml.transAxes
    kwr = dict(transform=Tr, ha='left', va='top', fontsize=9.5)
    ax_rot_fml.text(0.03, 0.97,
                    'Obrót SO(3)  (Girard §2.2, s. 22; §5.2.1, s. 78, równ. (5.1)):',
                    fontsize=9.0, fontweight='bold', color='#333',
                    transform=Tr, ha='left', va='top')
    ax_rot_fml.text(0.05, 0.86, s_gen, **kwr)
    ax_rot_fml.text(0.05, 0.71, s_sw,  **kwr)
    ax_rot_fml.plot([0.01, 0.99], [0.59, 0.59], color='#ccc', lw=0.8, transform=Tr)
    hdr_r = ('Dla x=(%.2f, %.2f, %.2f),  u=(%.3f, %.3f, %.3f),  θ=%.1f°:' %
             (x1, x2, x3, u1, u2, u3, theta_deg))
    ax_rot_fml.text(0.03, 0.56, hdr_r, fontsize=8.5, fontweight='bold', color='#333',
                    transform=Tr, ha='left', va='top')
    ax_rot_fml.text(0.05, 0.44, s_sub, **kwr)
    ax_rot_fml.text(0.05, 0.26, s_num, **kwr)

    ax_mink_fml.cla()
    ax_mink_fml.axis('off')
    ax_mink_fml.set_facecolor('#f0f5f0')

    bw   = np.cosh(phi / 2)
    bxyz = np.sinh(phi / 2) * v
    beta = np.tanh(phi)

    s_bgen = (r'$b = \cosh\!\left(\frac{\varphi}{2}\right)'
              r' + i\mathbf{v}\sinh\!\left(\frac{\varphi}{2}\right)$')
    s_bsw1 = r"$x^{\prime 0} = \cosh\varphi\cdot x^0 + \sinh\varphi\cdot(\mathbf{v}\!\cdot\!\mathbf{x})$"
    s_bsw2 = r"$\mathbf{v}\!\cdot\!\mathbf{x}' = \sinh\varphi\cdot x^0 + \cosh\varphi\cdot(\mathbf{v}\!\cdot\!\mathbf{x})$"

    s_bsub = (r'$b = \cosh(' + '%.2f' % (phi / 2) + r') + \sinh(' + '%.2f' % (phi / 2)
              + r')\left(' + '%.3f' % v[0] + r'\,\mathbf{i} + '
              + '%.3f' % v[1] + r'\,\mathbf{j} + '
              + '%.3f' % v[2] + r'\,\mathbf{k}\right)$')
    s_bnum = (r'$\quad = ' + '%.4f' % bw
              + ' ' + pm(bxyz[0]) + ' ' + fa(bxyz[0]) + r'\,\mathbf{i}'
              + ' ' + pm(bxyz[1]) + ' ' + fa(bxyz[1]) + r'\,\mathbf{j}'
              + ' ' + pm(bxyz[2]) + ' ' + fa(bxyz[2]) + r'\,\mathbf{k}$')
    s_bres = (r"$x^{\prime 0} = " + '%.4f' % x0_new
              + r',\quad \mathbf{v}\!\cdot\!\mathbf{x}^{\prime} = ' + '%.4f' % x_par
              + r',\quad s^2 = ' + '%.4f' % s_sq + r'$')

    Tm  = ax_mink_fml.transAxes
    kwm = dict(transform=Tm, ha='left', va='top', fontsize=9.5)
    ax_mink_fml.text(0.03, 0.97,
                     'Przekształcenie Lorentza  '
                     '(Girard §5.2.2, s. 79-80; §3.5.2, s. 48):',
                     fontsize=9.0, fontweight='bold', color='#333',
                     transform=Tm, ha='left', va='top')
    ax_mink_fml.text(0.05, 0.86, s_bgen, **kwm)
    ax_mink_fml.text(0.05, 0.70, s_bsw1, fontsize=9.0, transform=Tm, ha='left', va='top')
    ax_mink_fml.text(0.05, 0.59, s_bsw2, fontsize=9.0, transform=Tm, ha='left', va='top')
    ax_mink_fml.plot([0.01, 0.99], [0.49, 0.49], color='#bbb', lw=0.8, transform=Tm)
    hdr_m = ('Dla x⁰=%.2f, x=(%.2f,%.2f,%.2f), '
             'v=(%.3f,%.3f,%.3f), φ=%.2f (β≈%.3f):' %
             (x0, x1, x2, x3, v[0], v[1], v[2], phi, beta))
    ax_mink_fml.text(0.03, 0.46, hdr_m, fontsize=8.0, fontweight='bold', color='#333',
                     transform=Tm, ha='left', va='top')
    ax_mink_fml.text(0.05, 0.35, s_bsub, **kwm)
    ax_mink_fml.text(0.05, 0.20, s_bnum, **kwm)
    ax_mink_fml.text(0.05, 0.08, s_bres, **kwm)

    fig.canvas.draw_idle()

sl_theta.on_changed(update)
sl_phi.on_changed(update)

for tb in [tb_x1, tb_x2, tb_x3, tb_u1, tb_u2, tb_u3, tb_x0]:
    tb.on_submit(update)

update()

plt.show()
