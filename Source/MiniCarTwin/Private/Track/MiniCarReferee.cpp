#include "Track/MiniCarReferee.h"

#include "Dom/JsonObject.h"
#include "Math/RandomStream.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "TwinFrames.h"

void FMiniCarReferee::Reset(const FTrackDefinition& Track, const FTwinVehicleState& State, double InTargetDistanceM)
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

	TargetDistanceM = InTargetDistanceM > 0.0
		? InTargetDistanceM
		: (Track.Roads.Num() > 0 ? FMath::Max(1.0, Track.Roads[0].Length()) : 18.283);
	RouteCompletion = 0.0;
	InfractionPenalty = 1.0;
	DrivingScore = 0.0;
	MinClearanceM = 99.0;
	MinTtcS = 99.0;
	AccelLongMps2 = 0.0;
	AccelLatMps2 = 0.0;
	JerkMps3 = 0.0;
	SteerRateRadS = 0.0;
	YawRateRadS = 0.0;
	MaxAbsAccelLong = 0.0;
	MaxAbsAccelLat = 0.0;
	MaxAbsJerk = 0.0;
	MaxAbsSteerRate = 0.0;
	SumSqJerk = 0.0;
	SumSqLatAccel = 0.0;
	ComfortSamples = 0;

	bPrevHadState = true;
	PrevSpeed = State.Speed;
	PrevYaw = State.Yaw;
	PrevSteerAngle = State.SteerAngle;
	PrevAccelLong = 0.0;

	bPenalizedCollision = false;
	bPenalizedOffTrack = false;
	bPenalizedRedLight = false;
	bPenalizedStopSign = false;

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
	const TArray<FTrackPose2D> EmptyPoses;
	const TArray<FVector2D> EmptySizes;
	const TArray<double> EmptySpeeds;
	StepWithTraffic(Track, State, Body, TrafficLightState, HazardPoses, EmptyPoses, EmptySizes, EmptySpeeds, Dt);
}

void FMiniCarReferee::StepWithTraffic(
	const FTrackDefinition& Track,
	const FTwinVehicleState& State,
	const FMiniCarBody& Body,
	const FString& TrafficLightState,
	const TArray<FTrackPose2D>& HazardPoses,
	const TArray<FTrackPose2D>& NpcPoses,
	const TArray<FVector2D>& NpcHalfSizes,
	const TArray<double>& NpcSpeeds,
	double Dt)
{
	SimTime += Dt;
	if (Track.Roads.Num() == 0)
	{
		return;
	}

	// Comfort & kinematic derivatives
	if (bPrevHadState && Dt > 1e-6)
	{
		AccelLongMps2 = (State.Speed - PrevSpeed) / Dt;
		YawRateRadS = TwinFrames::WrapAngle(State.Yaw - PrevYaw) / Dt;
		AccelLatMps2 = State.Speed * YawRateRadS;
		SteerRateRadS = (State.SteerAngle - PrevSteerAngle) / Dt;
		if (ComfortSamples > 0)
		{
			JerkMps3 = (AccelLongMps2 - PrevAccelLong) / Dt;
			MaxAbsJerk = FMath::Max(MaxAbsJerk, FMath::Abs(JerkMps3));
			SumSqJerk += JerkMps3 * JerkMps3;
		}
		MaxAbsAccelLong = FMath::Max(MaxAbsAccelLong, FMath::Abs(AccelLongMps2));
		MaxAbsAccelLat = FMath::Max(MaxAbsAccelLat, FMath::Abs(AccelLatMps2));
		MaxAbsSteerRate = FMath::Max(MaxAbsSteerRate, FMath::Abs(SteerRateRadS));
		SumSqLatAccel += AccelLatMps2 * AccelLatMps2;
		++ComfortSamples;
		PrevAccelLong = AccelLongMps2;
	}
	bPrevHadState = true;
	PrevSpeed = State.Speed;
	PrevYaw = State.Yaw;
	PrevSteerAngle = State.SteerAngle;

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
	const double HalfLenCollision = 0.5 * Body.Length + 0.05;
	const double HalfWidCollision = 0.5 * Body.Width + 0.05;
	const double HalfLenBody = 0.5 * Body.Length;
	const double HalfWidBody = 0.5 * Body.Width;

	auto EvalObstacle = [&](double ObsX, double ObsY, double ObsHalfX, double ObsHalfY, double ObsLongSpeed)
	{
		const double Dx = ObsX - CenterX;
		const double Dy = ObsY - CenterY;
		const double LocalX = Dx * CosYaw + Dy * SinYaw;
		const double LocalY = -Dx * SinYaw + Dy * CosYaw;

		if (FMath::Abs(LocalX) < (HalfLenCollision + ObsHalfX - 0.055) && FMath::Abs(LocalY) < (HalfWidCollision + ObsHalfY - 0.055))
		{
			bCollision = true;
		}
		else if (FMath::Abs(LocalX) < HalfLenCollision && FMath::Abs(LocalY) < HalfWidCollision)
		{
			bCollision = true;
		}

		const double DxEdge = FMath::Max(0.0, FMath::Abs(LocalX) - (HalfLenBody + ObsHalfX));
		const double DyEdge = FMath::Max(0.0, FMath::Abs(LocalY) - (HalfWidBody + ObsHalfY));
		const double Clearance = FMath::Sqrt(DxEdge * DxEdge + DyEdge * DyEdge);
		MinClearanceM = FMath::Min(MinClearanceM, Clearance);

		if (LocalX > HalfLenBody && FMath::Abs(LocalY) < (HalfWidBody + ObsHalfY + 0.08))
		{
			const double ClosingSpeed = State.Speed - ObsLongSpeed;
			if (ClosingSpeed > 0.05)
			{
				const double Ttc = DxEdge / ClosingSpeed;
				MinTtcS = FMath::Min(MinTtcS, Ttc);
			}
		}
	};

	for (const FTrackPose2D& Hazard : HazardPoses)
	{
		EvalObstacle(Hazard.X, Hazard.Y, 0.055, 0.055, 0.0);
	}
	for (int32 Idx = 0; Idx < NpcPoses.Num(); ++Idx)
	{
		const FVector2D Half = NpcHalfSizes.IsValidIndex(Idx) ? NpcHalfSizes[Idx] : FVector2D(0.18, 0.09);
		const double Spd = NpcSpeeds.IsValidIndex(Idx) ? NpcSpeeds[Idx] : 0.0;
		EvalObstacle(NpcPoses[Idx].X, NpcPoses[Idx].Y, Half.X, Half.Y, Spd);
	}

	if (bCollision && !bPenalizedCollision)
	{
		InfractionPenalty *= 0.50;
		bPenalizedCollision = true;
	}
	if (bOffTrack && !bPenalizedOffTrack)
	{
		InfractionPenalty *= 0.65;
		bPenalizedOffTrack = true;
	}
	if (bRedLightViolation && !bPenalizedRedLight)
	{
		InfractionPenalty *= 0.70;
		bPenalizedRedLight = true;
	}
	if (bStopSignViolation && !bPenalizedStopSign)
	{
		InfractionPenalty *= 0.80;
		bPenalizedStopSign = true;
	}

	RouteCompletion = FMath::Clamp(ProgressM / FMath::Max(0.1, TargetDistanceM), 0.0, 1.0);
	DrivingScore = RouteCompletion * InfractionPenalty;
	bFinished = bOffTrack || bCollision || (LapCount >= 1);
}

FString FMiniCarReferee::BuildMetricsJson(
	const FTwinVehicleState& State,
	const TArray<FDynamicNpcActor>& Npcs,
	double ImuNoiseStd,
	int32 Seed,
	int32 StepIndex) const
{
	double ImuAx = AccelLongMps2;
	double ImuAy = AccelLatMps2;
	double ImuYawRate = YawRateRadS;
	if (ImuNoiseStd > 0.0)
	{
		FRandomStream Rng(Seed * 999983 + StepIndex * 4999 + 31);
		auto Gauss = [&Rng]()
		{
			const double U1 = FMath::Max(1e-7, static_cast<double>(Rng.FRand()));
			const double U2 = static_cast<double>(Rng.FRand());
			return FMath::Sqrt(-2.0 * FMath::Loge(U1)) * FMath::Cos(2.0 * UE_PI * U2);
		};
		ImuAx += ImuNoiseStd * Gauss();
		ImuAy += ImuNoiseStd * Gauss();
		ImuYawRate += 0.25 * ImuNoiseStd * Gauss();
	}

	TSharedRef<FJsonObject> Root = MakeShared<FJsonObject>();
	Root->SetNumberField(TEXT("route_completion"), RouteCompletion);
	Root->SetNumberField(TEXT("infraction_penalty"), InfractionPenalty);
	Root->SetNumberField(TEXT("driving_score"), DrivingScore);
	Root->SetNumberField(TEXT("min_clearance_m"), MinClearanceM);
	Root->SetNumberField(TEXT("min_ttc_s"), MinTtcS);
	Root->SetNumberField(TEXT("accel_long_mps2"), AccelLongMps2);
	Root->SetNumberField(TEXT("accel_lat_mps2"), AccelLatMps2);
	Root->SetNumberField(TEXT("jerk_mps3"), JerkMps3);
	Root->SetNumberField(TEXT("steer_rate_rad_s"), SteerRateRadS);
	Root->SetNumberField(TEXT("max_abs_accel_long"), MaxAbsAccelLong);
	Root->SetNumberField(TEXT("max_abs_accel_lat"), MaxAbsAccelLat);
	Root->SetNumberField(TEXT("max_abs_jerk"), MaxAbsJerk);
	Root->SetNumberField(TEXT("max_abs_steer_rate"), MaxAbsSteerRate);
	Root->SetNumberField(TEXT("rms_jerk_mps3"), RmsJerkMps3());
	Root->SetNumberField(TEXT("rms_lat_accel_mps2"), RmsLatAccelMps2());
	Root->SetNumberField(TEXT("imu_ax"), ImuAx);
	Root->SetNumberField(TEXT("imu_ay"), ImuAy);
	Root->SetNumberField(TEXT("imu_yaw_rate"), ImuYawRate);
	Root->SetNumberField(TEXT("ego_speed"), State.Speed);
	Root->SetNumberField(TEXT("slip_angle_rad"), State.SlipAngleRad);
	Root->SetNumberField(TEXT("lateral_speed_mps"), State.LateralSpeed);
	Root->SetNumberField(TEXT("dynamic_yaw_rate"), State.YawRate);

	TArray<TSharedPtr<FJsonValue>> NpcVals;
	for (const FDynamicNpcActor& Npc : Npcs)
	{
		TSharedRef<FJsonObject> Obj = MakeShared<FJsonObject>();
		Obj->SetStringField(TEXT("id"), Npc.Id);
		Obj->SetNumberField(TEXT("s"), Npc.StationM);
		Obj->SetNumberField(TEXT("lateral"), Npc.LateralM);
		Obj->SetNumberField(TEXT("speed"), Npc.SpeedMps);
		Obj->SetNumberField(TEXT("x"), Npc.X);
		Obj->SetNumberField(TEXT("y"), Npc.Y);
		Obj->SetBoolField(TEXT("triggered"), Npc.bTriggered);
		NpcVals.Add(MakeShared<FJsonValueObject>(Obj));
	}
	Root->SetArrayField(TEXT("npcs"), NpcVals);

	FString Out;
	const TSharedRef<TJsonWriter<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>> Writer =
		TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&Out);
	FJsonSerializer::Serialize(Root, Writer);
	return Out;
}
