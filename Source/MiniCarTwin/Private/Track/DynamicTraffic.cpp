#include "Track/DynamicTraffic.h"

#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "TwinFrames.h"

namespace
{
	double JsonNum(const TSharedPtr<FJsonObject>& Obj, const TCHAR* Key, double DefaultVal)
	{
		double Val = DefaultVal;
		if (Obj.IsValid() && Obj->TryGetNumberField(Key, Val))
		{
			return Val;
		}
		return DefaultVal;
	}

	FString JsonStr(const TSharedPtr<FJsonObject>& Obj, const TCHAR* Key, const FString& DefaultVal)
	{
		FString Val;
		if (Obj.IsValid() && Obj->TryGetStringField(Key, Val))
		{
			return Val;
		}
		return DefaultVal;
	}
}

void FDynamicTrafficManager::Reset(const FTrackDefinition& Track, const FString& ScenarioJson)
{
	Actors.Reset();
	if (ScenarioJson.IsEmpty() || Track.Roads.Num() == 0)
	{
		return;
	}

	TSharedPtr<FJsonObject> Root;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(ScenarioJson);
	if (!FJsonSerializer::Deserialize(Reader, Root) || !Root.IsValid())
	{
		return;
	}

	const TArray<TSharedPtr<FJsonValue>>* NpcArray = nullptr;
	if (!Root->TryGetArrayField(TEXT("npcs"), NpcArray) || !NpcArray)
	{
		return;
	}

	const FTrackRoad& Road = Track.Roads[0];
	for (int32 Idx = 0; Idx < NpcArray->Num(); ++Idx)
	{
		const TSharedPtr<FJsonObject> Obj = (*NpcArray)[Idx]->AsObject();
		if (!Obj.IsValid())
		{
			continue;
		}
		FDynamicNpcActor Npc;
		Npc.Id = JsonStr(Obj, TEXT("id"), FString::Printf(TEXT("npc_%d"), Idx));
		const FString KindStr = JsonStr(Obj, TEXT("kind"), TEXT("lead_vehicle")).ToLower();
		if (KindStr == TEXT("pedestrian"))
		{
			Npc.Kind = EDynamicNpcKind::Pedestrian;
			Npc.LengthM = JsonNum(Obj, TEXT("length"), 0.14);
			Npc.WidthM = JsonNum(Obj, TEXT("width"), 0.14);
			Npc.HeightM = JsonNum(Obj, TEXT("height"), 0.24);
			Npc.LateralStartM = JsonNum(Obj, TEXT("lateral_start"), -0.55);
			Npc.LateralEndM = JsonNum(Obj, TEXT("lateral_end"), 0.45);
			Npc.LateralM = JsonNum(Obj, TEXT("lateral"), Npc.LateralStartM);
			Npc.CrossSpeedMps = JsonNum(Obj, TEXT("cross_speed"), 0.55);
			Npc.TriggerDistM = JsonNum(Obj, TEXT("trigger_dist"), 2.4);
			Npc.SpeedMps = 0.0;
		}
		else if (KindStr == TEXT("cut_in_vehicle") || KindStr == TEXT("cut_in"))
		{
			Npc.Kind = EDynamicNpcKind::CutInVehicle;
			Npc.LengthM = JsonNum(Obj, TEXT("length"), 0.42);
			Npc.WidthM = JsonNum(Obj, TEXT("width"), 0.18);
			Npc.HeightM = JsonNum(Obj, TEXT("height"), 0.11);
			Npc.LateralStartM = JsonNum(Obj, TEXT("lateral_start"), 0.20);
			Npc.LateralEndM = JsonNum(Obj, TEXT("lateral_end"), -0.20);
			Npc.LateralM = JsonNum(Obj, TEXT("lateral"), Npc.LateralStartM);
			Npc.SpeedMps = JsonNum(Obj, TEXT("speed"), 0.40);
			Npc.TargetSpeedMps = JsonNum(Obj, TEXT("target_speed"), Npc.SpeedMps);
			Npc.MergeDurationS = FMath::Max(0.2, JsonNum(Obj, TEXT("merge_duration"), 1.6));
			Npc.TriggerDistM = JsonNum(Obj, TEXT("trigger_dist"), 2.0);
			Npc.BrakeDecelMps2 = JsonNum(Obj, TEXT("brake_decel"), 2.0);
		}
		else
		{
			Npc.Kind = EDynamicNpcKind::LeadVehicle;
			Npc.LengthM = JsonNum(Obj, TEXT("length"), 0.42);
			Npc.WidthM = JsonNum(Obj, TEXT("width"), 0.18);
			Npc.HeightM = JsonNum(Obj, TEXT("height"), 0.11);
			Npc.LateralM = JsonNum(Obj, TEXT("lateral"), -0.20);
			Npc.LateralStartM = Npc.LateralM;
			Npc.LateralEndM = Npc.LateralM;
			Npc.SpeedMps = JsonNum(Obj, TEXT("speed"), 0.45);
			Npc.TargetSpeedMps = JsonNum(Obj, TEXT("target_speed"), 0.0);
			Npc.TriggerDistM = JsonNum(Obj, TEXT("trigger_dist"), 2.1);
			Npc.BrakeDecelMps2 = JsonNum(Obj, TEXT("brake_decel"), 2.5);
		}
		Npc.StationM = Road.WrapStation(JsonNum(Obj, TEXT("s"), 4.0));
		UpdateActorPose(Track, Npc);
		Actors.Add(MoveTemp(Npc));
	}
}

void FDynamicTrafficManager::UpdateActorPose(const FTrackDefinition& Track, FDynamicNpcActor& Actor) const
{
	if (Track.Roads.Num() == 0)
	{
		return;
	}
	const FTrackRoad& Road = Track.Roads[0];
	const FTrackPose2D Pose = Road.PoseAt(Road.WrapStation(Actor.StationM)).Offset(Actor.LateralM);
	Actor.X = Pose.X;
	Actor.Y = Pose.Y;
	if (Actor.Kind == EDynamicNpcKind::Pedestrian)
	{
		const double Dir = (Actor.LateralEndM >= Actor.LateralStartM) ? (0.5 * UE_PI) : (-0.5 * UE_PI);
		Actor.Heading = TwinFrames::WrapAngle(Pose.Heading + Dir);
	}
	else
	{
		Actor.Heading = Pose.Heading;
	}
}

void FDynamicTrafficManager::Step(const FTrackDefinition& Track, const FTwinVehicleState& EgoState, double SimTime, double Dt)
{
	if (Track.Roads.Num() == 0 || Actors.Num() == 0 || Dt <= 0.0)
	{
		return;
	}
	const FTrackRoad& Road = Track.Roads[0];
	const FTrackProjection EgoProj = Road.Project(EgoState.X, EgoState.Y);

	for (FDynamicNpcActor& Actor : Actors)
	{
		const double AheadDist = Road.StationDelta(EgoProj.Station, Actor.StationM);
		if (!Actor.bTriggered && AheadDist >= -0.15 && AheadDist <= Actor.TriggerDistM)
		{
			Actor.bTriggered = true;
			Actor.TriggerTimeS = SimTime;
		}

		if (Actor.Kind == EDynamicNpcKind::LeadVehicle)
		{
			if (Actor.bTriggered)
			{
				if (Actor.SpeedMps > Actor.TargetSpeedMps)
				{
					Actor.SpeedMps = FMath::Max(Actor.TargetSpeedMps, Actor.SpeedMps - Actor.BrakeDecelMps2 * Dt);
				}
				else if (Actor.SpeedMps < Actor.TargetSpeedMps)
				{
					Actor.SpeedMps = FMath::Min(Actor.TargetSpeedMps, Actor.SpeedMps + Actor.BrakeDecelMps2 * Dt);
				}
			}
			Actor.StationM = Road.WrapStation(Actor.StationM + Actor.SpeedMps * Dt);
		}
		else if (Actor.Kind == EDynamicNpcKind::Pedestrian)
		{
			if (Actor.bTriggered)
			{
				const double Delta = Actor.LateralEndM - Actor.LateralM;
				const double MaxStep = Actor.CrossSpeedMps * Dt;
				if (FMath::Abs(Delta) <= MaxStep)
				{
					Actor.LateralM = Actor.LateralEndM;
				}
				else
				{
					Actor.LateralM += FMath::Sign(Delta) * MaxStep;
				}
			}
		}
		else if (Actor.Kind == EDynamicNpcKind::CutInVehicle)
		{
			if (Actor.bTriggered)
			{
				const double Elapsed = FMath::Max(0.0, SimTime - Actor.TriggerTimeS);
				const double Alpha = FMath::Clamp(Elapsed / Actor.MergeDurationS, 0.0, 1.0);
				Actor.LateralM = FMath::Lerp(Actor.LateralStartM, Actor.LateralEndM, Alpha);
				if (Actor.SpeedMps > Actor.TargetSpeedMps)
				{
					Actor.SpeedMps = FMath::Max(Actor.TargetSpeedMps, Actor.SpeedMps - Actor.BrakeDecelMps2 * Dt);
				}
			}
			Actor.StationM = Road.WrapStation(Actor.StationM + Actor.SpeedMps * Dt);
		}

		UpdateActorPose(Track, Actor);
	}
}

void FDynamicTrafficManager::GetScanObstacles(TArray<FTwinScanObstacle>& OutObstacles) const
{
	for (int32 Idx = 0; Idx < Actors.Num(); ++Idx)
	{
		const FDynamicNpcActor& Actor = Actors[Idx];
		if (Actor.Kind == EDynamicNpcKind::Pedestrian)
		{
			OutObstacles.Add(FTwinScanObstacle::MakeCircle(FVector2D(Actor.X, Actor.Y), 0.5 * Actor.WidthM, 200 + Idx));
		}
		else
		{
			OutObstacles.Add(FTwinScanObstacle::MakeBox(FVector2D(Actor.X, Actor.Y), FVector2D(0.5 * Actor.LengthM, 0.5 * Actor.WidthM), Actor.Heading, 200 + Idx));
		}
	}
}

void FDynamicTrafficManager::GetColliderData(TArray<FTrackPose2D>& OutPoses, TArray<FVector2D>& OutHalfSizes, TArray<double>& OutSpeeds) const
{
	OutPoses.Reset();
	OutHalfSizes.Reset();
	OutSpeeds.Reset();
	for (const FDynamicNpcActor& Actor : Actors)
	{
		OutPoses.Add(FTrackPose2D{Actor.X, Actor.Y, Actor.Heading});
		OutHalfSizes.Add(FVector2D(0.5 * Actor.LengthM, 0.5 * Actor.WidthM));
		OutSpeeds.Add(Actor.Kind == EDynamicNpcKind::Pedestrian ? 0.0 : Actor.SpeedMps);
	}
}
