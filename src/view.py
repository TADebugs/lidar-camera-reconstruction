"""Offscreen chase camera: draws the colored map, 3D boxes and path from above the robot."""
import moderngl
import numpy as np

_POINT_VS = """
#version 330
uniform mat4 vp; uniform vec3 eye; uniform float scale;
uniform vec3 robot; uniform vec2 heading; uniform float cut;
in vec3 pos; in vec3 rgb; out vec3 v_rgb;
void main() {
    gl_Position = vp * vec4(pos, 1.0);
    // Cutaway: hide walls and trees that would stand between the camera and the robot.
    float ahead = dot(pos.xy - robot.xy, heading);
    if (cut > 0.0 && pos.z - robot.z > 0.6 + 0.8 * max(ahead - 1.5, 0.0)) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    float d = distance(pos, eye);
    gl_PointSize = clamp(scale / d, 1.5, 40.0);
    v_rgb = mix(rgb, vec3(0.035, 0.043, 0.06), smoothstep(25.0, 80.0, d));
}"""
_POINT_FS = """
#version 330
in vec3 v_rgb; out vec4 color;
void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = dot(p, p);
    if (r > 1.0) discard;
    color = vec4(v_rgb * (1.0 - 0.25 * r), 1.0);
}"""
_LINE_VS = """
#version 330
uniform mat4 vp; in vec3 pos; in vec3 rgb; out vec3 v_rgb;
void main() { gl_Position = vp * vec4(pos, 1.0); v_rgb = rgb; }"""
_LINE_FS = "#version 330\nin vec3 v_rgb; out vec4 color; void main() { color = vec4(v_rgb, 1.0); }"

_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4),
          (0, 4), (1, 5), (2, 6), (3, 7)]


def look_at(eye, target, fov_deg, aspect, near=0.2, far=300.0):
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, [0, 0, 1.0])
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    V = np.eye(4)
    V[:3, :3] = [s, u, -f]
    V[:3, 3] = -V[:3, :3] @ eye
    t = 1 / np.tan(np.radians(fov_deg) / 2)
    P = np.zeros((4, 4))
    P[0, 0], P[1, 1] = t / aspect, t
    P[2, 2], P[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    P[3, 2] = -1
    return P @ V


_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]


def corners(center, size, T_world):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2
    return (s * size + center) @ T_world[:3, :3].T + T_world[:3, 3]


def box_solid(center, size, T_world, rgb):
    """36 triangle corners with simple shading, for the robot."""
    c, tri, col = corners(center, size, T_world), [], []
    for k, (a, b, d, e) in enumerate(_FACES):
        tri += [c[a], c[b], c[d], c[a], c[d], c[e]]
        col += [np.array(rgb) * (0.55, 0.7, 0.6, 0.6, 0.45, 1.0)[k]] * 6
    return np.array(tri), np.array(col)


def thick(segments, rgb, eye, px=0.0035):
    """Line endpoints to camera-facing strips, so lines stay visible at any distance."""
    a, b = segments[0::2], segments[1::2]
    ca, cb = rgb[0::2], rgb[1::2]
    side = np.cross(b - a, (a + b) / 2 - eye)
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
    wa = side * np.linalg.norm(a - eye, axis=1, keepdims=True) * px / 2
    wb = side * np.linalg.norm(b - eye, axis=1, keepdims=True) * px / 2
    pos = np.stack([a - wa, a + wa, b + wb, a - wa, b + wb, b - wb], 1).reshape(-1, 3)
    return pos, np.stack([ca, ca, cb, ca, cb, cb], 1).reshape(-1, 3)


def box_lines(center, size, T_world):
    """24 line endpoints for a box given in the robot frame."""
    c = corners(center, size, T_world)
    return np.array([c[i] for e in _EDGES for i in e])


class ChaseView:
    def __init__(self, width=1920, height=1080, voxel=0.1):
        self.size, self.voxel = (width, height), voxel
        self.ctx = moderngl.create_standalone_context(require=330)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.points = self.ctx.program(vertex_shader=_POINT_VS, fragment_shader=_POINT_FS)
        self.lines = self.ctx.program(vertex_shader=_LINE_VS, fragment_shader=_LINE_FS)
        self.fbo = self.ctx.simple_framebuffer(self.size)

    def _draw(self, prog, mode, pos, rgb):
        if len(pos) == 0:
            return
        buf = self.ctx.buffer(np.hstack([pos, rgb]).astype("f4").tobytes())
        vao = self.ctx.vertex_array(prog, [(buf, "3f 3f", "pos", "rgb")])
        vao.render(mode)
        vao.release()
        buf.release()

    def render(self, pos, rgb, eye, target, segments=None, segment_rgb=None, fov=60,
               solid=None, robot=None):
        """pos/rgb are the map (rgb 0 to 1). segments is 2Nx3 line endpoints.
        solid is (triangles, colors). robot is its 4x4 pose, which turns the cutaway on. Returns RGB."""
        w, h = self.size
        vp = look_at(np.asarray(eye, float), np.asarray(target, float), fov, w / h)
        gl = vp.T.astype("f4").tobytes()
        self.fbo.use()
        self.fbo.clear(0.035, 0.043, 0.06, 1.0)
        self.points["vp"].write(gl)
        self.points["eye"].value = tuple(map(float, eye))
        self.points["scale"].value = 1.5 * self.voxel * h / (2 * np.tan(np.radians(fov) / 2))
        self.points["cut"].value = 0.0 if robot is None else 1.0
        if robot is not None:
            f = robot[:2, 0] / np.linalg.norm(robot[:2, 0])
            self.points["robot"].value = tuple(map(float, robot[:3, 3]))
            self.points["heading"].value = tuple(map(float, f))
        self._draw(self.points, moderngl.POINTS, pos, rgb)
        self.lines["vp"].write(gl)
        if solid is not None:
            self._draw(self.lines, moderngl.TRIANGLES, *solid)
        if segments is not None:
            self._draw(self.lines, moderngl.TRIANGLES, *thick(segments, segment_rgb, np.asarray(eye, float)))
        img = np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(h, w, 3)
        return img[::-1].copy()


def display_colors(vmap):
    """Camera color where known; a cool gray by height where only LiDAR has been."""
    z = np.clip((vmap.pos[:, 2:3] + 1.5) / 5, 0, 1)
    shape = np.array([0.08, 0.105, 0.145]) + z * np.array([0.13, 0.16, 0.20])
    cam = np.clip(vmap.rgb / 255 * 1.1, 0, 1)
    return np.where(vmap.colored[:, None] > 0, cam, shape)


def chase_pose(T_world, back=7.5, up=5.5, ahead=4.0):
    """Eye and target for a camera behind and above the robot, kept level."""
    p, fwd = T_world[:3, 3], T_world[:3, 0].copy()
    fwd[2] = 0
    fwd /= np.linalg.norm(fwd)
    return p - fwd * back + [0, 0, up], p + fwd * ahead
