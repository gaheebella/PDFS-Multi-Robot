# [CURRENT] Anchor를 기준으로 로봇이 어디에 있는지 판정하기 위해 로봇별
# 상대 위치와 상대 heading을 좌표계 사이에서 합성·변환한다. 절대 world 좌표는
# 지도상의 공통 원점 기준 위치이고, local 좌표는 해당 로봇 위치를 원점으로
# 그 heading에 맞춘 상대 좌표다. local x는 전방(+)/후방(-), y는 우측(+)/좌측(-).
# 이 모듈은 world 절대 위치를 직접 사용하지 않는다.
#
# [CURRENT] final_pdfs의 통신 round → Robot.update_communication() →
# update_relative_pose(): 직접 Anchor 관측이 있으면 우선 사용하고, 그렇지
# 않으면 관측된 lower-hop 이웃의 유효 Neighbor Broadcast와 상대 관측을
# compose_relative_pose()로 합성한다. 그 결과에 is_behind_anchor()를 적용한다.
# 이후 Robot.update_recruitment_info()가 자세 유효성·후방 여부를 담고,
# update_state()의 FSM이 이를 Shepherd 모집/해제 조건으로 사용한다.
# 이웃도 앞선 round의 추정치를 전송할 수 있어 한 hop 합성이 반복되면
# multi-hop 추정이 된다. 직접 통신 여부에 따른 Hop 계산은 별도 모듈이 담당한다.
#
# 시뮬레이터는 perception에서 world 실제 위치·heading 차이를 센서 관측처럼
# 생성하고 거리 범위로 관측 가능성을 판단한다. 이 함수들은 그렇게 제공된
# 상대 정보와 메시지만 사용하며 실제 센서 오차 모델을 구현하지 않는다.
# Following은 직접 관측한 Anchor 또는 선택 Parent의 local 상대 위치로 속도를
# 계산한다. 여기서는 Anchor의 상대 위치와 heading을 함께 사용해 Anchor의
# 전후축에서 후방인지 판단한다. 추정 Anchor 위치 자체를 추종하는 것은 아니다.

from __future__ import annotations

import math


import pygame

from .geometry import normalize_angle


# =========================================================
# Relative Anchor Pose Composition [CURRENT]
# R(θ)v는 pygame.Vector2.rotate(θ)이며 각도 단위는 도, 거리 단위는
# 시뮬레이터 거리 단위다. 화면 좌표의 y는 아래쪽이 양수이고 local y는
# 우측이다. Pygame의 수학적 회전 연산을 좌표축 변환에 쓸 때 방향에 따라
# 부호를 구분한다. normalize_angle은 각도를 [-180, 180)으로 정규화한다.
# =========================================================

def position_in_anchor_frame(
    anchor_relative_position: pygame.Vector2 | None,
    anchor_relative_heading: float | None,
) -> pygame.Vector2 | None:
    """Return this robot's position expressed in the Anchor frame.

    ``anchor_relative_position`` is the Anchor position expressed in this
    robot's local frame and ``anchor_relative_heading`` is
    ``heading_anchor - heading_robot``. Local y is the robot's right-hand
    axis in the screen-coordinate simulator, so Pygame's Cartesian rotation
    sign is inverted when changing frames.
    """

    # [CURRENT] is_behind_anchor()가 호출한다. 입력 p_RA는 Robot local에서
    # 본 Anchor 위치, θ_RA는 heading_anchor - heading_robot이다. 출력은
    # Anchor local에서 본 Robot 위치 p_AR 또는 None이다.
    # 상대 위치가 없거나 heading이 없거나 유한하지 않으면 변환하지 않는다.
    # 위치 벡터 성분의 유한성은 여기서 별도로 검사하지 않는다.
    if (
        anchor_relative_position is None
        or anchor_relative_heading is None
        or not math.isfinite(anchor_relative_heading)
    ):
        return None

    # p_AR = -R(-normalize(θ_RA)) p_RA. 먼저 Robot→Anchor 벡터를
    # Anchor 축으로 회전한 뒤 부호를 뒤집어 Anchor→Robot 벡터를 구한다.
    # 예: θ_RA=0°, p_RA=(2, 0)이면 p_AR=(-2, 0), 즉 Anchor 뒤 2단위다.
    return -anchor_relative_position.rotate(
        -normalize_angle(anchor_relative_heading)
    )


def compose_relative_pose(
    neighbor_relative_position: pygame.Vector2 | None,
    neighbor_relative_heading: float | None,
    neighbor_anchor_position: pygame.Vector2 | None,
    neighbor_anchor_heading: float | None,
) -> tuple[pygame.Vector2, float] | None:
    """Compose a neighbor observation with that neighbor's Anchor pose.

    The returned pair is the Anchor position and heading in the observing
    robot's local frame. It implements the one-hop composition used repeatedly
    for multi-hop estimation. Invalid or incomplete input deliberately yields
    ``None`` so callers do not make a role decision from stale pose data.
    """

    # [CURRENT] Robot.update_relative_pose()의 직접 Anchor 비관측 경로에서 호출.
    # R=관측 로봇, N=이웃, A=Anchor로 두면 입력은 각각 R local의 p_RN,
    # θ_RN=heading_N-heading_R, N local의 p_NA, θ_NA=heading_A-heading_N.
    # 반환은 R local의 (p_RA, θ_RA), 입력이 불완전하면 None이다.
    # 상대 heading이 있어야 이웃 좌표계의 p_NA를 R 좌표계로 돌릴 수 있다.
    headings = (
        neighbor_relative_heading,
        neighbor_anchor_heading,
    )
    # 위치가 None이거나 두 heading 중 하나가 None/비유한이면 합성하지 않는다.
    # 위치 벡터 성분의 유한성 및 메시지의 시간 유효성은 이 함수가 검사하지 않는다.
    if (
        neighbor_relative_position is None
        or neighbor_anchor_position is None
        or any(
            heading is None or not math.isfinite(heading)
            for heading in headings
        )
    ):
        return None

    # p_RA = p_RN + R(normalize(θ_RN)) p_NA.
    # 이웃→Anchor 벡터를 R 축으로 회전한 다음 R→이웃 벡터를 더한다.
    # 예: p_RN=(1,0), θ_RN=90°, p_NA=(2,0)이면 p_RA=(1,2).
    anchor_position = (
        neighbor_relative_position
        + neighbor_anchor_position.rotate(
            normalize_angle(neighbor_relative_heading)
        )
    )
    # θ_RA = normalize(θ_RN + θ_NA): 두 상대 방향 차이를 연결한다.
    # 예를 들어 90°와 30°를 합치면 Anchor의 R 기준 heading은 120°다.
    anchor_heading = normalize_angle(
        neighbor_relative_heading + neighbor_anchor_heading
    )

    return anchor_position, anchor_heading


def is_behind_anchor(
    anchor_relative_position: pygame.Vector2 | None,
    anchor_relative_heading: float | None,
) -> bool:
    """Return whether this robot is behind the Anchor in the Anchor frame."""

    # [CURRENT] Robot.update_relative_pose()가 유효한 위치·heading을 얻은 뒤
    # 호출한다. Anchor local의 Robot 위치로 바꿔 x < 0인지 반환한다.
    # x=0은 후방이 아니며 변환 불가(None)도 False다. False만으로 전방과
    # 무효를 구분할 수 없으므로 호출 측은 relative_pose_valid를 별도 보관한다.
    position = position_in_anchor_frame(
        anchor_relative_position,
        anchor_relative_heading,
    )
    return position is not None and position.x < 0.0
