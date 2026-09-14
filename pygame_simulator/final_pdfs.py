from __future__ import annotations

import math
import os

import pygame


# Import the original simulator as a library.  Its own Robot class and SPH
# update functions remain the single implementation of robot behavior.
os.environ["SPH_DFS_LIBRARY_MODE"] = "1"
from pygame_simulator import single_junction_sph_dfs_environment as environment


# =========================================================
# Map geometry
# =========================================================

MAP_SCALE = 0.5
REFERENCE_ORIGIN = pygame.Vector2(78, 39)
MAP_ORIGIN = pygame.Vector2(205, 55)

REFERENCE_OUTER_BOUNDARY = (
    (208, 39),
    (524, 39),
    (524, 346),
    (302, 346),
    (302, 460),
    (208, 460),
    (208, 346),
    (78, 346),
    (78, 253),
    (208, 253),
)

REFERENCE_OBSTACLE = pygame.Rect(302, 133, 133, 120)


def scale_point(point: tuple[int, int]) -> tuple[int, int]:
    position = (
        MAP_ORIGIN
        + (pygame.Vector2(point) - REFERENCE_ORIGIN) * MAP_SCALE
    )

    return round(position.x), round(position.y)


OUTER_BOUNDARY = tuple(
    scale_point(point)
    for point in REFERENCE_OUTER_BOUNDARY
)

OBSTACLE_RECT = pygame.Rect(
    scale_point(REFERENCE_OBSTACLE.topleft),
    (
        round(REFERENCE_OBSTACLE.width * MAP_SCALE),
        round(REFERENCE_OBSTACLE.height * MAP_SCALE),
    ),
)

BASE_POSITION = pygame.Vector2(
    scale_point((255, 460))
)


BASE_CORRIDOR_TOP_LEFT = scale_point((208, 346))
BASE_CORRIDOR_BOTTOM_RIGHT = scale_point((302, 460))

BASE_CORRIDOR_RECT = pygame.Rect(
    BASE_CORRIDOR_TOP_LEFT,
    (
        BASE_CORRIDOR_BOTTOM_RIGHT[0]
        - BASE_CORRIDOR_TOP_LEFT[0],

        BASE_CORRIDOR_BOTTOM_RIGHT[1]
        - BASE_CORRIDOR_TOP_LEFT[1],
    ),
)


# =========================================================
# Visualization
# =========================================================

COLORS = {
    "background": (10, 13, 18),
    "panel": (21, 27, 35),
    "floor": (31, 42, 54),
    "wall": (76, 156, 196),
    "text": (226, 232, 240),
    "muted": (125, 139, 156),

}

WINDOW_SIZE = (640, 420)
MAP_PANEL = pygame.Rect(150, 25, 340, 320)


def draw_map(
    surface: pygame.Surface,
    font: pygame.font.Font,
) -> None:

    pygame.draw.rect(
        surface,
        COLORS["panel"],
        MAP_PANEL,
        border_radius=8,
    )

    pygame.draw.polygon(
        surface,
        COLORS["floor"],
        OUTER_BOUNDARY,
    )

    pygame.draw.polygon(
        surface,
        COLORS["wall"],
        OUTER_BOUNDARY,
        width=2,
    )

    # Central obstacle
    pygame.draw.rect(
        surface,
        COLORS["background"],
        OBSTACLE_RECT,
    )

    pygame.draw.rect(
        surface,
        COLORS["wall"],
        OBSTACLE_RECT,
        width=2,
    )

    label = font.render(
        "Base",
        True,
        COLORS["text"],
    )

    label_rect = label.get_rect(
        midtop=(
            round(BASE_POSITION.x),
            round(BASE_POSITION.y) + 6,
        )
    )

    surface.blit(
        label,
        label_rect,
    )


def draw_robots(
    surface: pygame.Surface,
    robots: list[environment.Robot],
    color_reference_density: float,
) -> None:
    robot_color = (220, 225, 230)
    display_radius = 2.0

    for robot in robots:
        pygame.draw.circle(
            surface,
            robot_color,
            (round(robot.position.x), round(robot.position.y)),
            display_radius,
        )


def create_staggered_grid_robots(
    robot_count: int,
) -> list[environment.Robot]:
    """Create the initial compressed triangular lattice in the Base corridor."""
    robots: list[environment.Robot] = []
    dx = environment.GRID_SPACING
    dy = math.sqrt(3.0) / 3.0 * dx

    usable_left = (
        environment.center_x
        - environment.half_width
        + environment.ROBOT_RADIUS
        + environment.INITIAL_GRID_SIDE_MARGIN
    )
    usable_right = (
        environment.center_x
        + environment.half_width
        - environment.ROBOT_RADIUS
        - environment.INITIAL_GRID_SIDE_MARGIN
    )
    top = (
        environment.center_y
        + environment.half_width
        + 12.0 * environment.MAP_SCALE
    )
    bottom = (
        environment.center_y
        + environment.half_width
        + environment.base_length
        - environment.ROBOT_RADIUS
        - 7.0 * environment.MAP_SCALE
    )
    max_columns = max(1, int((usable_right - usable_left) // dx) + 1)

    robot_id = 0
    row = 0
    while robot_id < robot_count:
        y = bottom - row * dy
        if y < top:
            print(f"Warning: only {len(robots)} robots fit in the entrance.")
            break

        row_count = (
            max_columns
            if row % 2 == 0
            else max(1, max_columns - 1)
        )
        row_width = (row_count - 1) * dx
        row_left = environment.center_x - 0.5 * row_width

        for column in range(row_count):
            if robot_id >= robot_count:
                break
            robots.append(
                environment.Robot(
                    row_left + column * dx,
                    y,
                    robot_id,
                )
            )
            robot_id += 1
        row += 1

    return robots


def compute_sph_only_forces(
    robots: list[environment.Robot],
    physics_grid,
) -> None:
    """HydroSwarm Eqs. (12)-(14): f_SPH = f_press + f_vis."""
    h_sq = environment.SMOOTHING_LENGTH**2

    for robot_i in robots:
        pressure_force = pygame.Vector2()
        viscosity_force = pygame.Vector2()

        for robot_j in environment.iter_physics_neighbor_candidates(
            robot_i,
            physics_grid,
        ):
            if robot_i is robot_j:
                continue

            r_ij = robot_i.position - robot_j.position
            distance_sq = r_ij.length_squared()

            if (
                distance_sq <= environment.EPSILON
                or distance_sq > h_sq
            ):
                continue

            gradient = environment.spiky_gradient(
                r_ij,
                environment.SMOOTHING_LENGTH,
            )
            pressure_coefficient = (
                robot_i.pressure
                / max(robot_i.density**2, environment.EPSILON)
                + robot_j.pressure
                / max(robot_j.density**2, environment.EPSILON)
            )
            pressure_force += -pressure_coefficient * gradient

            v_ij = robot_i.velocity - robot_j.velocity
            approach = v_ij.dot(r_ij)
            if approach < 0.0:
                mu_ij = (
                    environment.SMOOTHING_LENGTH
                    * approach
                    / (
                        distance_sq
                        + 0.01 * environment.SMOOTHING_LENGTH**2
                    )
                )
                c_i_sq = (
                    robot_i.pressure
                    + environment.PRESSURE_GAIN * robot_i.density
                ) / max(robot_i.density, environment.EPSILON)
                c_j_sq = (
                    robot_j.pressure
                    + environment.PRESSURE_GAIN * robot_j.density
                ) / max(robot_j.density, environment.EPSILON)
                c_ij = 0.5 * (
                    math.sqrt(max(c_i_sq, 0.0))
                    + math.sqrt(max(c_j_sq, 0.0))
                )
                mean_density = 0.5 * (
                    robot_i.density + robot_j.density
                )
                pi_ij = (
                    -environment.VISCOSITY_XI1 * c_ij * mu_ij
                    + environment.VISCOSITY_XI2 * mu_ij**2
                ) / max(mean_density, environment.EPSILON)
                viscosity_force += -pi_ij * gradient

        pressure_force = environment.limit_vector(
            pressure_force,
            environment.SPH_PRESSURE_FORCE_LIMIT,
        )
        viscosity_force = environment.limit_vector(
            viscosity_force,
            environment.SPH_VISCOSITY_FORCE_LIMIT,
        )
        robot_i.acceleration = environment.limit_vector(
            pressure_force + viscosity_force,
            environment.MAX_ACCELERATION,
        )
        robot_i.filtered_acceleration.update(robot_i.acceleration)
        robot_i.last_sph_pressure_force = pressure_force.length()
        robot_i.last_goal_force = 0.0


# =========================================================
# Main
# =========================================================

def main() -> None:

    pygame.init()

    pygame.display.set_caption("Half-Scale Map | Original SPH Base Ingress")

    screen = pygame.display.set_mode(
        WINDOW_SIZE
    )

    clock = pygame.time.Clock()

    font = pygame.font.Font(
        None,
        22,
    )

    # Reuse the original map variables with the half-scale map's Base,
    # Junction, and three immediate branch corridors.
    environment.MAP_SCALE = MAP_SCALE
    environment.center_x = (BASE_CORRIDOR_RECT.left + BASE_CORRIDOR_RECT.right) / 2.0
    environment.center_y = BASE_CORRIDOR_RECT.top - BASE_CORRIDOR_RECT.width / 2.0
    environment.corridor_width = BASE_CORRIDOR_RECT.width
    environment.half_width = BASE_CORRIDOR_RECT.width // 2
    environment.normal_length = scale_point((208, 253))[1] - scale_point((208, 39))[1]
    environment.right_length = scale_point((524, 253))[0] - scale_point((302, 253))[0]
    environment.base_length = BASE_CORRIDOR_RECT.height
    environment.cross_points = list(OUTER_BOUNDARY)
    environment.junction_rect = pygame.Rect(
        scale_point((208, 253)),
        (BASE_CORRIDOR_RECT.width, BASE_CORRIDOR_RECT.width),
    )
    environment.up_rect = pygame.Rect(
        scale_point((208, 39)),
        (BASE_CORRIDOR_RECT.width, environment.normal_length),
    )
    environment.left_rect = pygame.Rect(
        scale_point((78, 253)),
        (scale_point((208, 253))[0] - scale_point((78, 253))[0], BASE_CORRIDOR_RECT.width),
    )
    environment.right_rect = pygame.Rect(
        scale_point((302, 253)),
        (environment.right_length, BASE_CORRIDOR_RECT.width),
    )
    environment.bottom_rect = BASE_CORRIDOR_RECT.copy()
    environment.BRANCH_LENGTHS.update(
        UP=float(environment.normal_length),
        LEFT=float(environment.left_rect.width),
        RIGHT=float(environment.right_length),
    )
    environment.BASE_POSITION = BASE_POSITION.copy()
    environment.BASE_COMPRESSION_CENTER = BASE_POSITION.copy()
    environment.JUNCTION_STAGING_POSITION = pygame.Vector2(environment.junction_rect.center)
    environment.INITIAL_INGRESS_TARGET_Y = environment.junction_rect.top - 18.0 * environment.MAP_SCALE
    environment.floor_surface = pygame.Surface(
        (environment.SCREEN_WIDTH, environment.SCREEN_HEIGHT),
        pygame.SRCALPHA,
    )
    environment.floor_surface.fill((0, 0, 0, 0))
    pygame.draw.polygon(environment.floor_surface, (255, 255, 255, 255), environment.cross_points)
    environment.walkable_mask = pygame.mask.from_surface(environment.floor_surface)

    environment.ROBOT_COUNT = 250
    environment.ROBOT_RADIUS = 1.0
    environment.GRID_SPACING = 2.8
    environment.GRID_ROW_SPACING = environment.GRID_SPACING
    environment.INITIAL_GRID_SIDE_MARGIN = 2.0
    environment.SMOOTHING_LENGTH = 15.0
    environment.SAFE_RADIUS = 7.5 * MAP_SCALE
    environment.SPH_CELL_SIZE = environment.SMOOTHING_LENGTH
    environment.REFERENCE_EQUILIBRIUM_SPACING = 5.0
    environment.INITIAL_WALL_RESTITUTION = 0.0
    environment.PRESSURE_GAIN = 160.0
    environment.VISCOSITY_XI1 = 1.2
    environment.VISCOSITY_XI2 = 1.2
    environment.SPH_PRESSURE_FORCE_LIMIT = 35.0
    environment.SPH_VISCOSITY_FORCE_LIMIT = 80.0
    environment.MAX_ACCELERATION = 45.0
    environment.INITIAL_SAFE_MAX_SPEED = 6.0
    environment.INITIAL_JUNCTION_MAX_SPEED = 6.0
    environment.COMM_RANGE = 18.0
    environment.COMM_SAFE_DISTANCE = 15.0
    environment.COMM_BARRIER_START = 15.0
    environment.COMM_GUARD_START = 12.0
    environment.COMM_GUARD_HARD_LIMIT = float("inf")
    environment.CELL_SIZE = max(
        environment.SMOOTHING_LENGTH,
        environment.COMM_RANGE,
    )
    robots, reference_density, color_reference_density = environment.initialize_simulation()

    running = True

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

        frame_dt = max(clock.tick(environment.FPS) / 1000.0, 1.0 / 240.0)
        frame_dt = min(frame_dt, environment.INITIAL_INGRESS_MAX_DT)

        substep_dt = frame_dt / 8.0
        for _ in range(8):
            environment.simulation_time += substep_dt
            physics_grid = environment.build_physics_grid(robots)
            environment.compute_densities(robots, physics_grid)
            environment.compute_pressures(robots, reference_density)
            compute_sph_only_forces(robots, physics_grid)
            for robot in robots:
                robot.update(substep_dt)
        environment.update_communication_system(
            robots,
            environment.build_spatial_grid(robots),
        )

        screen.fill(COLORS["background"])

        draw_map(
            screen,
            font,
        )

        draw_robots(screen, robots, color_reference_density)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
