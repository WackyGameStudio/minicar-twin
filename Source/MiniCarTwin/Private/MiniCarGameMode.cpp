#include "MiniCarGameMode.h"

#include "Engine/GameInstance.h"
#include "Engine/GameViewportClient.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "HAL/PlatformMisc.h"
#include "ImageCore.h"
#include "ImageUtils.h"
#include "MiniCarHUD.h"
#include "MiniCarTwin.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "ShaderCompiler.h"
#include "Track/TrackBuilder.h"
#include "TwinBridgeSubsystem.h"
#include "TwinLockstepHub.h"
#include "TwinVehicleMovementComponent.h"
#include "UnrealClient.h"

namespace
{
	/** Frames to render after switching views before capturing (camera lag, temporal AA history). */
	constexpr int32 SettleFrames = 30;

	const TCHAR* ViewFileName(EMiniCarView View)
	{
		switch (View)
		{
		case EMiniCarView::Front: return TEXT("front");
		case EMiniCarView::Top: return TEXT("top");
		default: return TEXT("chase");
		}
	}
}

AMiniCarGameMode::AMiniCarGameMode()
{
	DefaultPawnClass = AMiniCarPawn::StaticClass();
	HUDClass = AMiniCarHUD::StaticClass();
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.bStartWithTickEnabled = true;
}

ATrackBuilder* AMiniCarGameMode::FindTrack() const
{
	for (TActorIterator<ATrackBuilder> It(GetWorld()); It; ++It)
	{
		return *It;
	}
	return nullptr;
}

AMiniCarPawn* AMiniCarGameMode::FindCar() const
{
	if (APlayerController* PC = GetWorld()->GetFirstPlayerController())
	{
		if (AMiniCarPawn* Car = Cast<AMiniCarPawn>(PC->GetPawn()))
		{
			return Car;
		}
	}
	for (TActorIterator<AMiniCarPawn> It(GetWorld()); It; ++It)
	{
		return *It;
	}
	return nullptr;
}

AActor* AMiniCarGameMode::ChoosePlayerStart_Implementation(AController* Player)
{
	if (ATrackBuilder* Track = FindTrack())
	{
		return Track;
	}
	return Super::ChoosePlayerStart_Implementation(Player);
}

APawn* AMiniCarGameMode::SpawnDefaultPawnFor_Implementation(AController* NewPlayer, AActor* StartSpot)
{
	if (ATrackBuilder* Track = FindTrack(); Track && Track->EnsureLoaded())
	{
		return SpawnDefaultPawnAtTransform(NewPlayer, Track->GetSpawnTransform());
	}
	return Super::SpawnDefaultPawnFor_Implementation(NewPlayer, StartSpot);
}

void AMiniCarGameMode::StartPlay()
{
	Super::StartPlay();

	FString Shots;
	if (!FParse::Value(FCommandLine::Get(), TEXT("MiniCarShots="), Shots, false))
	{
		return;
	}
	TArray<FString> Names;
	Shots.ParseIntoArray(Names, TEXT(","));
	for (const FString& Name : Names)
	{
		ShotViews.Add(Name == TEXT("front") ? EMiniCarView::Front : (Name == TEXT("top") ? EMiniCarView::Top : EMiniCarView::Chase));
	}
	ShotDir = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("Screenshots"), TEXT("MiniCar"));
	FParse::Value(FCommandLine::Get(), TEXT("MiniCarShotDir="), ShotDir);
	FParse::Value(FCommandLine::Get(), TEXT("MiniCarShotDelay="), ShotDelay);
	ShotDir = FPaths::ConvertRelativePathToFull(ShotDir);
	ScreenshotHandle = UGameViewportClient::OnScreenshotCaptured().AddUObject(this, &AMiniCarGameMode::HandleScreenshot);
	UE_LOG(LogMiniCarTwin, Log, TEXT("Capturing %d view(s) to %s after %.1f s"), ShotViews.Num(), *ShotDir, ShotDelay);
}

void AMiniCarGameMode::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (UGameInstance* GI = GetGameInstance())
	{
		if (UTwinBridgeSubsystem* Bridge = GI->GetSubsystem<UTwinBridgeSubsystem>())
		{
			if (FTwinLockstepHub* Hub = Bridge->GetLockstep())
			{
				Hub->CancelPending();
			}
		}
	}
	UGameViewportClient::OnScreenshotCaptured().Remove(ScreenshotHandle);
	Super::EndPlay(EndPlayReason);
}

void AMiniCarGameMode::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	ProcessLockstepRequests();

	if (ShotViews.Num() == 0 || bShotPending)
	{
		return;
	}
	if (GetWorld()->GetTimeSeconds() < ShotDelay || (GShaderCompilingManager && GShaderCompilingManager->IsCompiling()))
	{
		return;
	}
	if (ShotIndex >= ShotViews.Num())
	{
		UE_LOG(LogMiniCarTwin, Log, TEXT("Screenshots done, exiting"));
		ShotViews.Reset();
		FPlatformMisc::RequestExit(false, TEXT("MiniCarShots"));
		return;
	}

	AMiniCarPawn* Car = nullptr;
	if (APlayerController* PlayerController = GetWorld()->GetFirstPlayerController())
	{
		Car = Cast<AMiniCarPawn>(PlayerController->GetPawn());
	}
	if (!Car)
	{
		return;
	}
	if (FramesInView == 0)
	{
		Car->SetView(ShotViews[ShotIndex]);
	}
	if (++FramesInView < SettleFrames)
	{
		return;
	}
	bShotPending = true;
	FScreenshotRequest::RequestScreenshot(false);
}

void AMiniCarGameMode::HandleScreenshot(int32 Width, int32 Height, const TArray<FColor>& Colors)
{
	if (!bShotPending || !ShotViews.IsValidIndex(ShotIndex))
	{
		return;
	}
	TArray<FColor> Opaque = Colors;
	for (FColor& Color : Opaque)
	{
		Color.A = 255;
	}
	const FString Path = FPaths::Combine(ShotDir, FString::Printf(TEXT("%s.png"), ViewFileName(ShotViews[ShotIndex])));
	const bool bSaved = FImageUtils::SaveImageByExtension(*Path, FImageView(Opaque.GetData(), Width, Height));
	UE_LOG(LogMiniCarTwin, Log, TEXT("Screenshot %s (%dx%d): %s"), *Path, Width, Height, bSaved ? TEXT("saved") : TEXT("FAILED"));
	++ShotIndex;
	FramesInView = 0;
	bShotPending = false;
}

namespace
{
	void FillLockstepObservation(
		const ATrackBuilder* Track,
		AMiniCarPawn* Car,
		const FMiniCarReferee& Referee,
		const FDynamicTrafficManager& Traffic,
		const FTwinVehicleState& State,
		bool bCaptureCamera,
		bool bCaptureDepth,
		bool bCaptureScan,
		double LidarNoiseStdM,
		double LidarDropoutProb,
		double ImuNoiseStd,
		int32 Seed,
		int32 StepIndex,
		FTwinLockstepObservation& Out)
	{
		Out.SimTime = Referee.SimTime;
		Out.X = State.X;
		Out.Y = State.Y;
		Out.Yaw = State.Yaw;
		Out.Speed = State.Speed;
		Out.SteerAngle = State.SteerAngle;
		Out.StationM = Referee.StationM;
		Out.LateralOffsetM = Referee.LateralOffsetM;
		Out.ProgressM = Referee.ProgressM;
		Out.LapCount = Referee.LapCount;
		Out.bOffTrack = Referee.bOffTrack;
		Out.bRedLightViolation = Referee.bRedLightViolation;
		Out.bStopSignViolation = Referee.bStopSignViolation;
		Out.bCollision = Referee.bCollision;
		Out.bFinished = Referee.bFinished;
		Out.TrafficLightState = Track ? Track->GetTrafficLightState() : TEXT("green");
		if (bCaptureCamera && Car)
		{
			Car->CaptureFrontRgb(Out.ImgWidth, Out.ImgHeight, Out.ImgRgb);
		}
		else
		{
			Out.ImgWidth = 0;
			Out.ImgHeight = 0;
			Out.ImgRgb.Reset();
		}
		if (bCaptureDepth && Car)
		{
			int32 DepthW = 0, DepthH = 0;
			Car->CaptureFrontDepthMm(DepthW, DepthH, Out.ImgDepthU16);
			if (Out.ImgWidth == 0)
			{
				Out.ImgWidth = DepthW;
				Out.ImgHeight = DepthH;
			}
		}
		else
		{
			Out.ImgDepthU16.Reset();
		}
		if (bCaptureScan && Car && Track)
		{
			TArray<FTwinScanObstacle> Obstacles;
			Track->GetStaticScanObstacles(Obstacles);
			Traffic.GetScanObstacles(Obstacles);
			Car->CaptureScan2D(Obstacles, LidarNoiseStdM, LidarDropoutProb, Seed, StepIndex, Out.ScanRangesF32, Out.ScanCount);
		}
		else
		{
			Out.ScanRangesF32.Reset();
			Out.ScanCount = 0;
		}
		Out.MetricsJson = Referee.BuildMetricsJson(State, Traffic.GetActors(), ImuNoiseStd, Seed, StepIndex);
		Out.Status = TEXT("ok");
	}
}

void AMiniCarGameMode::ProcessLockstepRequests()
{
	UGameInstance* GI = GetGameInstance();
	UTwinBridgeSubsystem* Bridge = GI ? GI->GetSubsystem<UTwinBridgeSubsystem>() : nullptr;
	FTwinLockstepHub* Hub = Bridge ? Bridge->GetLockstep() : nullptr;
	if (!Hub)
	{
		return;
	}

	TArray<TSharedRef<FTwinLockstepRequest, ESPMode::ThreadSafe>> Pending;
	if (Hub->Drain(Pending) == 0)
	{
		return;
	}

	ATrackBuilder* Track = FindTrack();
	AMiniCarPawn* Car = FindCar();
	if (!Track || !Car || !Car->GetMovement())
	{
		for (const auto& Req : Pending)
		{
			Req->Observation.Status = TEXT("missing_track_or_car");
			Req->bHandled = false;
			Req->DoneEvent->Trigger();
		}
		return;
	}

	for (const auto& Req : Pending)
	{
		if (Req->bIsReset)
		{
			const FTwinLockstepResetArgs& Args = Req->ResetArgs;
			Track->ApplyLayoutAndStyle(Args.LayoutId, Args.StyleId);
			Track->ApplyDomainRandomization(Args.DrSunPitchDeg, Args.DrSunYawDeg, Args.DrExposureEv);

			LidarNoiseStdM = 0.0;
			LidarDropoutProb = 0.0;
			ImuNoiseStd = 0.0;
			TrafficCycleSwitchSec = 5.0;
			EpisodeSeed = Args.Seed;
			StepCounter = 0;
			double TargetDistanceM = 0.0;
			bool bDeterministicRender = false;
			FTwinBicycleParams DynParams = Car->GetConfig().Dynamics;
			if (!Args.ScenarioJson.IsEmpty())
			{
				TSharedPtr<FJsonObject> ScenObj;
				if (FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Args.ScenarioJson), ScenObj) && ScenObj.IsValid())
				{
					ScenObj->TryGetNumberField(TEXT("lidar_noise_std_m"), LidarNoiseStdM);
					ScenObj->TryGetNumberField(TEXT("lidar_dropout_prob"), LidarDropoutProb);
					ScenObj->TryGetNumberField(TEXT("imu_noise_std"), ImuNoiseStd);
					ScenObj->TryGetNumberField(TEXT("traffic_cycle_sec"), TrafficCycleSwitchSec);
					ScenObj->TryGetNumberField(TEXT("target_distance_m"), TargetDistanceM);
					ScenObj->TryGetBoolField(TEXT("deterministic_render"), bDeterministicRender);
					ScenObj->TryGetBoolField(TEXT("use_dynamic_bicycle"), DynParams.bUseDynamicModel);
					double Val = 0.0;
					if (ScenObj->TryGetNumberField(TEXT("road_friction_mu"), Val) && Val > 0.01)
					{
						DynParams.RoadFrictionMu = Val;
					}
					if (ScenObj->TryGetNumberField(TEXT("cornering_stiffness_front"), Val) && Val > 0.05)
					{
						DynParams.CorneringStiffnessFront = Val;
					}
					if (ScenObj->TryGetNumberField(TEXT("cornering_stiffness_rear"), Val) && Val > 0.05)
					{
						DynParams.CorneringStiffnessRear = Val;
					}
				}
			}
			Car->GetMovement()->Params = DynParams;

			bTrafficCycleMode = Args.TrafficLightState.Equals(TEXT("cycle"), ESearchCase::IgnoreCase);
			const FString InitialLight = bTrafficCycleMode ? TEXT("red") : (Args.TrafficLightState.IsEmpty() ? TEXT("green") : Args.TrafficLightState);
			Track->SetTrafficLightState(InitialLight);
			Track->SetHazardState(true, Args.bHazardEnabled, Args.HazardStationM, -0.20);

			Car->Control = EMiniCarControl::External;
			Car->GetMovement()->bAutoStep = false;
			Car->SetFrontCameraPitchDeg(Args.DrCamPitchDeg);
			Car->SetDeterministicCapture(bDeterministicRender);

			FTrackPose2D SpawnPose;
			const FTrackDefinition& Def = Track->GetTrack();
			if (Args.StartStationM >= 0.0 && Def.Roads.Num() > 0)
			{
				const FTrackRoad& Road = Def.Roads[0];
				SpawnPose = Road.PoseAt(Road.WrapStation(Args.StartStationM)).Offset(Args.LateralOffsetM);
				SpawnPose.Heading += Args.YawOffsetRad;
			}
			else if (Track->GetSpawnPose(SpawnPose))
			{
				SpawnPose.Heading += Args.YawOffsetRad;
			}
			Car->SetPoseImmediate(SpawnPose.X, SpawnPose.Y, SpawnPose.Heading);
			Traffic.Reset(Def, Args.ScenarioJson);
			Track->SyncDynamicNpcMeshes(Traffic.GetActors());
			Referee.Reset(Def, Car->GetMovement()->GetState(), TargetDistanceM);

			FillLockstepObservation(
				Track, Car, Referee, Traffic, Car->GetMovement()->GetState(),
				true, false, Car->GetConfig().bHasLidar,
				LidarNoiseStdM, LidarDropoutProb, ImuNoiseStd, EpisodeSeed, StepCounter,
				Req->Observation);
			Req->bHandled = true;
			Req->DoneEvent->Trigger();
		}
		else
		{
			const FTwinLockstepStepArgs& Args = Req->StepArgs;
			Car->Control = EMiniCarControl::External;
			UTwinVehicleMovementComponent* Move = Car->GetMovement();
			Move->bAutoStep = false;

			FTwinVehicleCommand Cmd;
			Cmd.Speed = Args.SpeedMps;
			Cmd.SteerAngle = Args.SteerRad;
			Move->SetCommand(Cmd);

			const double Dt = 1.0 / FMath::Max(10.0, Move->Params.StepHz);
			TArray<FTrackPose2D> Hazards;
			Track->GetActiveHazardPoses(Hazards);
			const FTrackDefinition& Def = Track->GetTrack();
			const FMiniCarBody& Body = Car->GetConfig().Body;
			const int32 NumSteps = FMath::Max(1, Args.NumSteps);

			TArray<FTrackPose2D> NpcPoses;
			TArray<FVector2D> NpcHalfSizes;
			TArray<double> NpcSpeeds;
			for (int32 StepIdx = 0; StepIdx < NumSteps; ++StepIdx)
			{
				Move->StepFixed(1);
				if (bTrafficCycleMode && Referee.SimTime >= TrafficCycleSwitchSec)
				{
					Track->SetTrafficLightState(TEXT("green"));
					bTrafficCycleMode = false;
				}
				Traffic.Step(Def, Move->GetState(), Referee.SimTime, Dt);
				Traffic.GetColliderData(NpcPoses, NpcHalfSizes, NpcSpeeds);
				Referee.StepWithTraffic(Def, Move->GetState(), Body, Track->GetTrafficLightState(), Hazards, NpcPoses, NpcHalfSizes, NpcSpeeds, Dt);
			}
			Track->SyncDynamicNpcMeshes(Traffic.GetActors());
			Car->SyncVisualsAfterStep();
			++StepCounter;
			FillLockstepObservation(
				Track, Car, Referee, Traffic, Move->GetState(),
				Args.bCaptureCamera, Args.bCaptureDepth, Args.bCaptureScan,
				LidarNoiseStdM, LidarDropoutProb, ImuNoiseStd, EpisodeSeed, StepCounter,
				Req->Observation);
			Req->bHandled = true;
			Req->DoneEvent->Trigger();
		}
	}
}
