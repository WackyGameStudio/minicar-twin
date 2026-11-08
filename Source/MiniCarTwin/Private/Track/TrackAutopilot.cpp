#include "Track/TrackAutopilot.h"

#include "Track/TrackDefinition.h"
#include "TwinFrames.h"

namespace TrackAutopilot
{
	FTwinVehicleCommand Compute(const FTrackRoad& Road, const FTwinVehicleState& State, const FTwinBicycleParams& Vehicle,
		const FTrackAutopilotParams& Params, FTrackProjection* OutProjection)
	{
		const FTrackProjection Projection = Road.Project(State.X, State.Y);
		if (OutProjection)
		{
			*OutProjection = Projection;
		}

		const double Lookahead = Params.LookaheadMin + Params.LookaheadGain * FMath::Abs(State.Speed);
		const FTrackPose2D Target = Road.PoseAt(Projection.Station + Lookahead).Offset(Params.LateralOffset);
		const double Dx = Target.X - State.X;
		const double Dy = Target.Y - State.Y;
		const double Distance = FMath::Max(FMath::Sqrt(Dx * Dx + Dy * Dy), 1e-3);
		const double Alpha = TwinFrames::WrapAngle(FMath::Atan2(Dy, Dx) - State.Yaw);

		FTwinVehicleCommand Command;
		// pure pursuit for the rear-axle reference: curvature = 2 sin(alpha) / distance
		Command.SteerAngle = FMath::Atan2(2.0 * Vehicle.Wheelbase * FMath::Sin(Alpha), Distance);
		Command.Speed = Params.CruiseSpeed;
		return Command;
	}
}
