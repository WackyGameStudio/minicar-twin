#include "Track/MiniCarReferee.h"

void FMiniCarReferee::Reset(const FTrackDefinition& Track, const FTwinVehicleState& State)
{
	SimTime = 0.0;
	ProgressM = 0.0;
	LapCount = 0;
	bOffTrack = false;
	bRedLightViolation = false;
	bStopSignViolation = false;
	bCollision = false;
	bFinished = false;
	StopRules.Reset();

	if (Track.Roads.Num() > 0)
	{
		const FTrackProjection Proj = Track.Roads[0].Project(State.X, State.Y);
		StationM = Proj.Station;
		LateralOffsetM = Proj.Lateral;
		LastStationM = Proj.Station;
	}
	else
	{
		StationM = 0.0;
		LateralOffsetM = 0.0;
		LastStationM = 0.0;
	}

	for (const FTrackProp& Prop : Track.Props)
	{
		if (Prop.StopLine.IsEmpty())
		{
			continue;
		}
		for (const FTrackStopLine& Line : Track.StopLines)
		{
			if (Line.Id == Prop.StopLine)
			{
				FMiniCarStopRuleState Rule;
				Rule.StopLineId = Line.Id;
				Rule.PropType = Prop.Type;
				Rule.Lanes = Line.Lanes;
				Rule.StationM = Line.Station;
				StopRules.Add(Rule);
				break;
			}
		}
	}
}

void FMiniCarReferee::Step(
	const FTrackDefinition& Track,
	const FTwinVehicleState& State,
	const FMiniCarBody& Body,
	const FString& TrafficLightState,
	const TArray<FTrackPose2D>& HazardPoses,
	double Dt)
{
	SimTime += Dt;
	if (Track.Roads.Num() == 0)
	{
		return;
	}

	const FTrackRoad& Road = Track.Roads[0];
	const double RoadLength = FMath::Max(1e-6, Road.Length());
	const FTrackProjection Proj = Road.Project(State.X, State.Y);
	StationM = Proj.Station;
	LateralOffsetM = Proj.Lateral;

	const double DeltaS = Road.StationDelta(LastStationM, StationM);
	ProgressM += DeltaS;
	LastStationM = StationM;
	LapCount = FMath::Max(0, FMath::FloorToInt(ProgressM / RoadLength));

	if (!Track.IsInsideMat(State.X, State.Y) || FMath::Abs(Proj.Lateral) > Road.HalfWidth() + 0.08)
	{
		bOffTrack = true;
	}

	const bool bIsRed = TrafficLightState.Equals(TEXT("red"), ESearchCase::IgnoreCase);
	for (FMiniCarStopRuleState& Rule : StopRules)
	{
		const bool bInLane = Rule.Lanes == TEXT("both")
			|| (Rule.Lanes == TEXT("right") && Proj.Lateral <= 0.06)
			|| (Rule.Lanes == TEXT("left") && Proj.Lateral >= -0.06);

		const double SignedDelta = Road.StationDelta(Rule.StationM, StationM);

		if (Rule.PropType == TEXT("sign_stop"))
		{
			if (bInLane && SignedDelta >= -1.50 && SignedDelta <= 0.18)
			{
				if (FMath::Abs(State.Speed) < 0.05)
				{
					Rule.DwellSec += Dt;
					if (Rule.DwellSec >= 0.30)
					{
						Rule.bCleared = true;
					}
				}
			}
			else if (bInLane && SignedDelta > 0.18 && SignedDelta < 0.60 && State.Speed > 0.05)
			{
				if (!Rule.bCleared)
				{
					bStopSignViolation = true;
				}
			}
			else if (FMath::Abs(SignedDelta) > 2.0)
			{
				Rule.DwellSec = 0.0;
				Rule.bCleared = false;
			}
		}
		else if (Rule.PropType == TEXT("traffic_light"))
		{
			if (bIsRed && bInLane && SignedDelta > 0.02 && SignedDelta < 0.45 && State.Speed > 0.05)
			{
				bRedLightViolation = true;
			}
		}
	}

	const double CosYaw = FMath::Cos(State.Yaw);
	const double SinYaw = FMath::Sin(State.Yaw);
	const double CenterOffset = 0.5 * Body.Length - Body.RearOverhang;
	const double CenterX = State.X + CosYaw * CenterOffset;
	const double CenterY = State.Y + SinYaw * CenterOffset;
	const double HalfLen = 0.5 * Body.Length + 0.05;
	const double HalfWid = 0.5 * Body.Width + 0.05;

	for (const FTrackPose2D& Hazard : HazardPoses)
	{
		const double Dx = Hazard.X - CenterX;
		const double Dy = Hazard.Y - CenterY;
		const double LocalX = Dx * CosYaw + Dy * SinYaw;
		const double LocalY = -Dx * SinYaw + Dy * CosYaw;
		if (FMath::Abs(LocalX) < HalfLen && FMath::Abs(LocalY) < HalfWid)
		{
			bCollision = true;
			break;
		}
	}

	bFinished = bOffTrack || bCollision || (LapCount >= 1);
}
