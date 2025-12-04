import torch
import torch.nn.functional as F


def get_pixelated_zero_plane(height, width, dtype, device):
    return torch.tensor([[
        [0.0, 0.0, 0.0],
        [-(width - 1) / 2, -(height - 1) / 2, 0.0],
        [(width - 1) / 2, -(height - 1) / 2, 0.0]
    ]], dtype=dtype, device=device)


def get_axis(series, eps=1e-20):
    p1p2 = series[:, 1:3, :] - series[:, 0:1, :]
    ax_x = p1p2[:, 1, :] - p1p2[:, 0, :]
    ax_x = F.normalize(ax_x, p=2.0, dim=-1, eps=eps)
    ax_y = -p1p2[:, 1, :] - p1p2[:, 0, :]
    ax_y = F.normalize(ax_y, p=2.0, dim=-1, eps=eps)
    ax_z = torch.cross(ax_x, ax_y, dim=-1)
    ax_z = F.normalize(ax_z, p=2.0, dim=-1, eps=eps)
    axis = torch.stack([ax_x, ax_y, ax_z], dim=1)
    return axis


def euler_from_matrix(matrix, eps=1e-6):
    i, j, k = 0, 1, 2
    M = matrix[:, :3, :3]

    cy = torch.sqrt(M[:, i, i] * M[:, i, i] + M[:, j, i] * M[:, j, i])
    ax = torch.atan2(M[:, k, j], M[:, k, k])
    ay = torch.atan2(-M[:, k, i], cy)
    az = torch.atan2(M[:, j, i], M[:, i, i])
    flag = cy <= eps
    ax2 = torch.atan2(-M[:, j, k], M[:, j, j])
    ax[flag, ...] = ax2[flag, ...]
    az[flag, ...] = 0

    a = torch.stack([ax, ay, az], dim=-1)
    return a


def euler_matrix(angle):
    i, j, k = 0, 1, 2
    ai, aj, ak = angle[:, 0], angle[:, 1], angle[:, 2]

    si, sj, sk = torch.sin(ai), torch.sin(aj), torch.sin(ak)
    ci, cj, ck = torch.cos(ai), torch.cos(aj), torch.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk

    M = torch.eye(4, dtype=ai.dtype, device=ai.device).unsqueeze(0).repeat(len(ai), 1, 1)
    M[:, i, i] = cj * ck
    M[:, i, j] = sj * sc - cs
    M[:, i, k] = sj * cc + ss
    M[:, j, i] = cj * sk
    M[:, j, j] = sj * ss + cc
    M[:, j, k] = sj * cs - sc
    M[:, k, i] = -sj
    M[:, k, j] = cj * si
    M[:, k, k] = cj * ci

    return M


def quaternion_matrix(quaternion, eps=1e-6):
    n = torch.bmm(quaternion.unsqueeze(1), quaternion.unsqueeze(2)).squeeze(2)

    q = quaternion * torch.sqrt(2.0 / n)
    q = torch.bmm(q.unsqueeze(2), q.unsqueeze(1))

    a = torch.stack([1.0 - q[:, 2, 2] - q[:, 3, 3], q[:, 1, 2] - q[:, 3, 0], q[:, 1, 3] + q[:, 2, 0]], dim=-1)
    b = torch.stack([q[:, 1, 2] + q[:, 3, 0], 1.0 - q[:, 1, 1] - q[:, 3, 3], q[:, 2, 3] - q[:, 1, 0]], dim=-1)
    c = torch.stack([q[:, 1, 3] - q[:, 2, 0], q[:, 2, 3] + q[:, 1, 0], 1.0 - q[:, 1, 1] - q[:, 2, 2]], dim=-1)
    matrix = torch.stack([a, b, c], dim=1)
    matrix = F.pad(matrix, (0, 1, 0, 1))
    matrix[:, 3, 3] = 1

    eye = torch.eye(4, dtype=quaternion.dtype, device=quaternion.device).unsqueeze(0).expand(len(n), 4, 4)
    flag = n.squeeze(1) < eps
    matrix[flag] = eye[flag]
    return matrix


def quaternion_from_matrix(matrix, isprecise=False):
    if isprecise:
        q = torch.empty(len(matrix), 4, dtype=matrix.dtype, device=matrix.device)
        t = torch.diagonal(matrix, dim1=-2, dim2=-1).sum(dim=-1)
        flag1 = t > matrix[:, 3, 3]
        q[flag1, 0] = t[flag1]
        q[flag1, 3] = matrix[flag1, 1, 0] - matrix[flag1, 0, 1]
        q[flag1, 2] = matrix[flag1, 0, 2] - matrix[flag1, 2, 0]
        q[flag1, 1] = matrix[flag1, 2, 1] - matrix[flag1, 1, 2]
        flag2 = ~flag1
        i = torch.zeros(len(t[flag2]), dtype=torch.long, device=matrix.device)
        j = i + 1
        k = j + 1
        flag2_1 = matrix[flag2, 1, 1] > matrix[flag2, 0, 0]
        i[flag2_1], j[flag2_1], k[flag2_1] = 1, 2, 0
        flag2_2 = matrix[flag2, 2, 2] > matrix[flag2, i, i]
        i[flag2_2], j[flag2_2], k[flag2_2] = 2, 0, 1
        t[flag2] = matrix[flag2, i, i] - (matrix[flag2, j, j] + matrix[flag2, k, k]) + matrix[flag2, 3, 3]
        q[flag2, i] = t[flag2]
        q[flag2, j] = matrix[flag2, i, j] + matrix[flag2, j, i]
        q[flag2, k] = matrix[flag2, k, i] + matrix[flag2, i, k]
        q[flag2, 3] = matrix[flag2, k, j] - matrix[flag2, j, k]
        q[flag2] = q[flag2][:, [3, 0, 1, 2]]
        q = q * 0.5 / torch.sqrt(t * matrix[:, 3, 3]).unsqueeze(-1)
    else:
        m00 = matrix[:, 0, 0]
        m01 = matrix[:, 0, 1]
        m02 = matrix[:, 0, 2]
        m10 = matrix[:, 1, 0]
        m11 = matrix[:, 1, 1]
        m12 = matrix[:, 1, 2]
        m20 = matrix[:, 2, 0]
        m21 = matrix[:, 2, 1]
        m22 = matrix[:, 2, 2]
        zeros = torch.zeros_like(m00)
        K = torch.stack([
            torch.stack([m00 - m11 - m22, zeros, zeros, zeros], dim=-1),
            torch.stack([m01 + m10, m11 - m00 - m22, zeros, zeros], dim=-1),
            torch.stack([m02 + m20, m12 + m21, m22 - m00 - m11, zeros], dim=-1),
            torch.stack([m21 - m12, m02 - m20, m10 - m01, m00 + m11 + m22], dim=-1)
        ], dim=1)
        K = K / 3.0
        w, V = torch.linalg.eigh(K.cpu())
        w, V = w.to(matrix.device), V.to(matrix.device)
        V = V[:, [3, 0, 1, 2]]
        q = V[torch.arange(len(V)), :, torch.argmax(w, dim=-1)]
    flag = q[:, 0] < 0.0
    q[flag] = -q[flag]
    return q


def affine_matrix_from_points(v0, v1):
    t0 = -torch.mean(v0, dim=-1)
    v0 = v0 + t0.unsqueeze(-1)
    t1 = -torch.mean(v1, dim=-1)
    v1 = v1 + t1.unsqueeze(-1)

    u, s, vh = torch.svd(torch.bmm(v1, v0.permute(0, 2, 1)).cpu())
    if u.device != v0.device:
        u, vh = torch.cat([u, vh], dim=-1).to(v0.device).split(3, dim=-1)
    vh = vh.permute(0, 2, 1)
    R = torch.bmm(u, vh)

    flag = torch.det(R) < 0.0
    out = u[:, :, 2:3] * (vh[:, 2:3, :] * 2.0)
    R[flag, ...] = R[flag, ...] - out[flag, ...]

    M = torch.cat([R, torch.sum(R * t0.unsqueeze(1), dim=-1, keepdim=True) - t1.unsqueeze(-1)], dim=-1)
    M = F.pad(M, [0, 0, 0, 1])
    M[:, -1, -1] = 1.0
    return M


def series_to_dof(series):
    angle_mat = get_axis(series[:-1]).permute(0, 2, 1)
    angle_mat_inv = torch.inverse(angle_mat)

    p0p1 = torch.bmm(torch.cat([angle_mat_inv, angle_mat_inv], dim=0), torch.cat([series[:-1, :, :] - series[:-1, 0:1, :], series[1:, :, :] - series[:-1, 0:1, :]], dim=0).permute(0, 2, 1))
    trmat_ax_p0 = affine_matrix_from_points(p0p1[:len(angle_mat_inv)], p0p1[len(angle_mat_inv):])
    angle_ax_p0 = euler_from_matrix(trmat_ax_p0)

    dist_ax_p0_tr = trmat_ax_p0[:, :3, 3]

    dofs = torch.cat([dist_ax_p0_tr, angle_ax_p0], dim=-1)
    return dofs


def dof_to_series(start_point, dof):
    b, t, _ = dof.shape
    dof = dof.view(b * t, -1)
    matrix = euler_matrix(dof[:, 3:])
    matrix[:, :3, 3] = dof[:, :3]
    matrix = matrix.view(b, t, 4, 4)

    start_axis = get_axis(start_point).permute(0, 2, 1)
    start_matrix = torch.cat([start_axis, start_point[:, 0, :].unsqueeze(-1)], dim=-1)
    start_matrix = F.pad(start_matrix, (0, 0, 0, 1))
    start_matrix[:, 3, 3] = 1
    start_matrix_inv = torch.inverse(start_matrix)

    matrix_chain = [start_matrix]
    for idx in range(matrix.shape[1]):
        matrix_chain.append(torch.bmm(matrix_chain[-1], matrix[:, idx]))
    matrix_chain = torch.stack(matrix_chain, dim=1)

    start_point_4d = F.pad(start_point, (0, 1))
    start_point_4d[:, :, 3] = 1
    series = torch.einsum('btij,bjk,bkl->btil', matrix_chain, start_matrix_inv, start_point_4d.permute(0, 2, 1)).permute(0, 1, 3, 2)[..., :3]

    return series
