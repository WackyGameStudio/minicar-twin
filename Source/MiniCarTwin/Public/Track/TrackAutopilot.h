#pragma once

#include "CoreMinimal.h"
#include "TwinBicycleModel.h"

struct FTrackProjection;
struct FTrackRoad;

/**
 * Ground-truth lane follower: pure pursuit on the known lane centre line.
 *
 * It reads the true track geometry and vehicle pose, so it is an oracle, not a perception-based driver. Uses:
 * driving the car while generating data, an upper-bound baseline in closed-loop evaluation, and integration tests.
 */
struct FTrackAutopilotParams
{
	/** Lane centre offset from the road reference line (m, left +). The right lane of a two-lane road is -LaneWidth/2. */
	double LateralOffset = -0.20;
	double LookaheadMin = 0.35;
	/** Additional lookahead per m/s of speed (s). */
	double LookaheadGain = 0.3;
	double CruiseSpeed = 0.8;
};

namespace TrackAutopilot
{
	MINICARTWIN_API FTwinVehicleCommand Compute(const FTrackRoad& Road, const FTwinVehicleState& State, const FTwinBicycleParams& Vehicle,
		const FTrackAutopilotParams& Params, FTrackProjection* OutProjection = nullptr);
}
