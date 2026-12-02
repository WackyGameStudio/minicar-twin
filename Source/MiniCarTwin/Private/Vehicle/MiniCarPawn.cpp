#include "Vehicle/MiniCarPawn.h"

#include "Camera/CameraComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/TextureRenderTarget2D.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/SpringArmComponent.h"
#include "HAL/UnrealMemory.h"
#include "InputCoreTypes.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Math/Float16Color.h"
#include "Math/RandomStream.h"
#include "MiniCarTwin.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Track/TrackAutopilot.h"
#include "Track/TrackBuilder.h"
#include "TwinFrames.h"
#include "TwinJson.h"
#include "TwinVehicleMovementComponent.h"
#include "UObject/ConstructorHelpers.h"

#include <limits>

namespace
{
	const TCHAR* ProxyMaterialPath = TEXT("/Game/TwinTrack/Materials/M_Proxy.M_Proxy");
	const TCHAR* FallbackMaterialPath = TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial");
	const FLinearColor BodyColor(0.85f, 0.22f, 0.04f);
	const FLinearColor WheelColor(0.025f, 0.025f, 0.025f);
	const FLinearColor MastColor(0.18f, 0.18f, 0.2f);

	const TCHAR* ViewName(EMiniCarView View)
	{
		switch (View)
		{
		case EMiniCarView::Front: return TEXT("front");
		case EMiniCarView::Top: return TEXT("top");
		default: return TEXT("chase");
		}
	}
}

AMiniCarPawn::AMiniCarPawn()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PrePhysics;

	BaseLink = CreateDefaultSubobject<USceneComponent>(TEXT("BaseLink"));
	RootComponent = BaseLink;

	static ConstructorHelpers::FObjectFinder<UStaticMesh> CubeMesh(TEXT("/Engine/BasicShapes/Cube.Cube"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> CylinderMesh(TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
	auto MakeMesh = [this](const TCHAR* Name, UStaticMesh* Mesh)
	{
		UStaticMeshComponent* Component = CreateDefaultSubobject<UStaticMeshComponent>(Name);
		Component->SetupAttachment(BaseLink);
		Component->SetStaticMesh(Mesh);
		Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		Component->SetGenerateOverlapEvents(false);
		return Component;
	};
	Body = MakeMesh(TEXT("Body"), CubeMesh.Object);
	CameraMast = MakeMesh(TEXT("CameraMast"), CubeMesh.Object);
	WheelFrontLeft = MakeMesh(TEXT("WheelFrontLeft"), CylinderMesh.Object);
	WheelFrontRight = MakeMesh(TEXT("WheelFrontRight"), CylinderMesh.Object);
	WheelRearLeft = MakeMesh(TEXT("WheelRearLeft"), CylinderMesh.Object);
	WheelRearRight = MakeMesh(TEXT("WheelRearRight"), CylinderMesh.Object);

	Movement = CreateDefaultSubobject<UTwinVehicleMovementComponent>(TEXT("Movement"));

	FrontCamera = CreateDefaultSubobject<UCameraComponent>(TEXT("FrontCamera"));
	FrontCamera->SetupAttachment(BaseLink);
	FrontCamera->bConstrainAspectRatio = true;
	FrontCamera->SetAutoActivate(false);

	FrontCapture = CreateDefaultSubobject<USceneCaptureComponent2D>(TEXT("FrontCapture"));
	FrontCapture->SetupAttachment(FrontCamera);
	FrontCapture->bCaptureEveryFrame = false;
	FrontCapture->bCaptureOnMovement = false;
	FrontCapture->bAlwaysPersistRenderingState = true;
	FrontCapture->CaptureSource = ESceneCaptureSource::SCS_FinalColorLDR;
	FrontCapture->ShowFlags.SetMotionBlur(false);

	FrontDepthCapture = CreateDefaultSubobject<USceneCaptureComponent2D>(TEXT("FrontDepthCapture"));
	FrontDepthCapture->SetupAttachment(FrontCamera);
	FrontDepthCapture->bCaptureEveryFrame = false;
	FrontDepthCapture->bCaptureOnMovement = false;
	FrontDepthCapture->bAlwaysPersistRenderingState = false;
	FrontDepthCapture->CaptureSource = ESceneCaptureSource::SCS_SceneDepth;

	ChaseArm = CreateDefaultSubobject<USpringArmComponent>(TEXT("ChaseArm"));
	ChaseArm->SetupAttachment(BaseLink);
	ChaseArm->SetRelativeLocation(FVector(10.0, 0.0, 12.0));
	ChaseArm->SetRelativeRotation(FRotator(-24.0, 0.0, 0.0));
	ChaseArm->TargetArmLength = 130.0f;
	ChaseArm->bDoCollisionTest = false;
	ChaseArm->bInheritPitch = false;
	ChaseArm->bInheritRoll = false;
	ChaseArm->bEnableCameraLag = true;
	ChaseArm->CameraLagSpeed = 8.0f;
	ChaseArm->bEnableCameraRotationLag = true;
	ChaseArm->CameraRotationLagSpeed = 6.0f;

	ChaseCamera = CreateDefaultSubobject<UCameraComponent>(TEXT("ChaseCamera"));
	ChaseCamera->SetupAttachment(ChaseArm, USpringArmComponent::SocketName);
	ChaseCamera->SetFieldOfView(70.0f);
}

void AMiniCarPawn::BeginPlay()
{
	Super::BeginPlay();

	ProxyMaterial = LoadObject<UMaterialInterface>(nullptr, ProxyMaterialPath);
	if (!ProxyMaterial)
	{
		ProxyMaterial = LoadObject<UMaterialInterface>(nullptr, FallbackMaterialPath);
	}
	LoadConfig();
	ApplyConfig();

	for (TActorIterator<ATrackBuilder> It(GetWorld()); It; ++It)
	{
		Track = *It;
		break;
	}
	if (ATrackBuilder* TrackActor = Track.Get())
	{
		Movement->SetFrameToWorld(TrackActor->GetTrackToWorld());
		const FMiniCarBody BodySize = Config.Body;
		// footprint: body or wheels, whichever is wider
		const double HalfWidth = 0.5 * FMath::Max(BodySize.Width, BodySize.TrackWidth + BodySize.WheelWidth);
		const TWeakObjectPtr<ATrackBuilder> WeakTrack = Track;
		Movement->StateValidator = [WeakTrack, BodySize, HalfWidth](const FTwinVehicleState& State)
		{
			const ATrackBuilder* Builder = WeakTrack.Get();
			return !Builder || !Builder->IsLoaded()
				|| Builder->IsInsideArena(FTrackPose2D{State.X, State.Y, State.Yaw}, BodySize.Front(), BodySize.RearOverhang, HalfWidth);
		};
	}
	else
	{
		UE_LOG(LogMiniCarTwin, Warning, TEXT("No TrackBuilder in the level; the car drives in the world frame"));
	}
	Movement->InitStateFromOwner();
	Movement->AddTickPrerequisiteActor(this);

	if (FParse::Param(FCommandLine::Get(), TEXT("MiniCarAutopilot")))
	{
		Control = EMiniCarControl::Autopilot;
	}
	FString ViewOption;
	if (FParse::Value(FCommandLine::Get(), TEXT("MiniCarView="), ViewOption))
	{
		View = ViewOption == TEXT("front") ? EMiniCarView::Front : (ViewOption == TEXT("top") ? EMiniCarView::Top : EMiniCarView::Chase);
	}
	SetView(View);

	const FTwinVehicleState State = Movement->GetState();
	UE_LOG(LogMiniCarTwin, Log, TEXT("MiniCar '%s' at (%.3f, %.3f) m, yaw %.1f deg in the track frame; %s"),
		*Config.Id, State.X, State.Y, FMath::RadiansToDegrees(State.Yaw), Control == EMiniCarControl::Autopilot ? TEXT("autopilot") : TEXT("manual"));
}

void AMiniCarPawn::LoadConfig()
{
	FString Override;
	if (FParse::Value(FCommandLine::Get(), TEXT("MiniCarVehicle="), Override))
	{
		VehicleFile = Override;
	}
	FString Error;
	if (!FMiniCarVehicleConfig::LoadFromFile(TwinPaths::ResolveProjectPath(VehicleFile), Config, Error))
	{
		UE_LOG(LogMiniCarTwin, Error, TEXT("Vehicle config failed to load, using built-in defaults:\n%s"), *Error);
		Config = FMiniCarVehicleConfig();
		Config.Id = TEXT("defaults");
		Config.Cameras.Add(FTwinCameraModel());
	}
}

void AMiniCarPawn::ApplyConfig()
{
	Movement->Params = Config.Dynamics;
	const FMiniCarBody& B = Config.Body;

	// BasicShapes are 1 m, so scales are sizes in metres
	Body->SetRelativeLocation(TwinFrames::RosToUePosition(FVector(0.5 * B.Length - B.RearOverhang, 0.0, B.GroundClearance + 0.5 * B.Height)));
	Body->SetRelativeScale3D(FVector(B.Length, B.Width, B.Height));

	FrontWheelX = Config.Dynamics.Wheelbase;
	const FVector WheelScale(2.0 * B.WheelRadius, 2.0 * B.WheelRadius, B.WheelWidth);
	auto PlaceWheel = [&B, &WheelScale](UStaticMeshComponent* Wheel, double X, double Y)
	{
		Wheel->SetRelativeLocation(TwinFrames::RosToUePosition(FVector(X, Y, B.WheelRadius)));
		Wheel->SetRelativeRotation(FRotator(0.0, 0.0, 90.0)); // cylinder axis along the axle
		Wheel->SetRelativeScale3D(WheelScale);
	};
	PlaceWheel(WheelFrontLeft, FrontWheelX, 0.5 * B.TrackWidth);
	PlaceWheel(WheelFrontRight, FrontWheelX, -0.5 * B.TrackWidth);
	PlaceWheel(WheelRearLeft, 0.0, 0.5 * B.TrackWidth);
	PlaceWheel(WheelRearRight, 0.0, -0.5 * B.TrackWidth);

	const FTwinCameraModel* Camera = Config.FindCamera(TEXT("front"));
	if (!Camera && Config.Cameras.Num() > 0)
	{
		Camera = &Config.Cameras[0];
	}
	if (Camera)
	{
		FrontCamera->SetRelativeTransform(Camera->MountTransformUe());
		FrontCamera->SetFieldOfView(Camera->HorizontalFovDeg());
		FrontCamera->SetAspectRatio(static_cast<float>(Camera->Width) / static_cast<float>(Camera->Height));
		if (FrontCapture)
		{
			FrontCapture->FOVAngle = static_cast<float>(Camera->HorizontalFovDeg());
			if (!FrontRenderTarget)
			{
				FrontRenderTarget = NewObject<UTextureRenderTarget2D>(this);
			}
			FrontRenderTarget->bAutoGenerateMips = false;
			FrontRenderTarget->InitCustomFormat(Camera->Width, Camera->Height, PF_B8G8R8A8, false);
			FrontCapture->TextureTarget = FrontRenderTarget;
		}
		if (FrontDepthCapture)
		{
			FrontDepthCapture->FOVAngle = static_cast<float>(Camera->HorizontalFovDeg());
			if (!FrontDepthTarget)
			{
				FrontDepthTarget = NewObject<UTextureRenderTarget2D>(this);
			}
			FrontDepthTarget->bAutoGenerateMips = false;
			FrontDepthTarget->InitCustomFormat(Camera->Width, Camera->Height, PF_FloatRGBA, false);
			FrontDepthCapture->TextureTarget = FrontDepthTarget;
		}
		if (!Camera->IsCentredSquarePixel())
		{
			UE_LOG(LogMiniCarTwin, Warning, TEXT("Camera '%s': fx != fy or an off-centre principal point is not reproduced by the viewport camera"), *Camera->Name);
		}
		const double Roof = B.GroundClearance + B.Height;
		const double MastHeight = FMath::Max(0.01, Camera->MountPosition.Z - Roof);
		CameraMast->SetRelativeLocation(TwinFrames::RosToUePosition(FVector(Camera->MountPosition.X - 0.012, Camera->MountPosition.Y, Roof + 0.5 * MastHeight)));
		CameraMast->SetRelativeScale3D(FVector(0.02, 0.03, MastHeight));
	}

	Paint(Body, BodyColor);
	Paint(CameraMast, MastColor);
	for (UStaticMeshComponent* Wheel : {WheelFrontLeft.Get(), WheelFrontRight.Get(), WheelRearLeft.Get(), WheelRearRight.Get()})
	{
		Paint(Wheel, WheelColor);
	}
}

void AMiniCarPawn::Paint(UStaticMeshComponent* Component, const FLinearColor& Color)
{
	if (Component && ProxyMaterial)
	{
		UMaterialInstanceDynamic* Material = UMaterialInstanceDynamic::Create(ProxyMaterial, Component);
		Material->SetVectorParameterValue(TEXT("Color"), Color);
		Component->SetMaterial(0, Material);
	}
}

void AMiniCarPawn::SetFrontCameraPitchDeg(double PitchDeg)
{
	const FTwinCameraModel* BaseCam = Config.FindCamera(TEXT("front"));
	FTwinCameraModel Cam = BaseCam ? *BaseCam : (Config.Cameras.Num() > 0 ? Config.Cameras[0] : FTwinCameraModel());
	Cam.MountPitchDeg = PitchDeg;
	if (FrontCamera)
	{
		FrontCamera->SetRelativeTransform(Cam.MountTransformUe());
	}
}

void AMiniCarPawn::SetPoseImmediate(double X, double Y, double Yaw)
{
	FTwinVehicleState NewState;
	NewState.X = X;
	NewState.Y = Y;
	NewState.Yaw = Yaw;
	NewState.Speed = 0.0;
	NewState.SteerAngle = 0.0;
	Movement->ResetState(NewState);
	Progress = 0.0;
	bHasStation = false;
	UpdateWheels();
	UpdateProgress();
}

void AMiniCarPawn::SyncVisualsAfterStep()
{
	UpdateWheels();
	UpdateProgress();
}

bool AMiniCarPawn::CaptureFrontRgb(int32& OutWidth, int32& OutHeight, TArray<uint8>& OutRgb)
{
	OutWidth = 0;
	OutHeight = 0;
	OutRgb.Reset();
	if (!FrontCapture || !FrontRenderTarget)
	{
		return false;
	}
	FrontCapture->CaptureScene();
	FTextureRenderTargetResource* Resource = FrontRenderTarget->GameThread_GetRenderTargetResource();
	if (!Resource)
	{
		return false;
	}
	TArray<FColor> Pixels;
	FReadSurfaceDataFlags ReadFlags(RCM_UNorm);
	ReadFlags.SetLinearToGamma(false);
	if (!Resource->ReadPixels(Pixels, ReadFlags))
	{
		return false;
	}
	OutWidth = FrontRenderTarget->SizeX;
	OutHeight = FrontRenderTarget->SizeY;
	OutRgb.SetNumUninitialized(Pixels.Num() * 3);
	for (int32 Index = 0; Index < Pixels.Num(); ++Index)
	{
		const FColor& P = Pixels[Index];
		OutRgb[Index * 3 + 0] = P.R;
		OutRgb[Index * 3 + 1] = P.G;
		OutRgb[Index * 3 + 2] = P.B;
	}
	return true;
}

bool AMiniCarPawn::CaptureFrontDepthMm(int32& OutWidth, int32& OutHeight, TArray<uint8>& OutDepthU16)
{
	OutWidth = 0;
	OutHeight = 0;
	OutDepthU16.Reset();
	if (!FrontDepthCapture || !FrontDepthTarget)
	{
		return false;
	}
	FrontDepthCapture->CaptureScene();
	FTextureRenderTargetResource* Resource = FrontDepthTarget->GameThread_GetRenderTargetResource();
	if (!Resource)
	{
		return false;
	}
	TArray<FFloat16Color> Pixels;
	if (!Resource->ReadFloat16Pixels(Pixels))
	{
		return false;
	}
	OutWidth = FrontDepthTarget->SizeX;
	OutHeight = FrontDepthTarget->SizeY;
	OutDepthU16.SetNumUninitialized(Pixels.Num() * sizeof(uint16));
	uint16* Dst = reinterpret_cast<uint16*>(OutDepthU16.GetData());
	for (int32 Index = 0; Index < Pixels.Num(); ++Index)
	{
		const float DepthCm = Pixels[Index].R.GetFloat();
		const float DepthMm = (FMath::IsFinite(DepthCm) && DepthCm > 0.0f) ? (DepthCm * 10.0f) : 65535.0f;
		Dst[Index] = static_cast<uint16>(FMath::Clamp(FMath::RoundToInt(DepthMm), 0, 65535));
	}
	return true;
}

void AMiniCarPawn::CaptureScan2D(
	TConstArrayView<FTwinScanObstacle> Obstacles,
	double NoiseStdM,
	double DropoutProb,
	int32 Seed,
	int32 StepIndex,
	TArray<uint8>& OutRangesF32,
	int32& OutCount) const
{
	OutRangesF32.Reset();
	OutCount = 0;
	if (!Movement)
	{
		return;
	}
	FTwinScan2DParams Params = Config.Lidar;
	if (!Config.bHasLidar)
	{
		Params.MountPosition = FVector2D(0.28, 0.0);
		Params.AngleMinDeg = -135.0;
		Params.AngleMaxDeg = 135.0;
		Params.ResolutionDeg = 1.5;
		Params.RangeMin = 0.05;
		Params.RangeMax = 6.0;
	}

	const FTwinVehicleState State = Movement->GetState();
	FTwinLaserScan Scan;
	TwinScan2D::Scan(Params, FVector2D(State.X, State.Y), State.Yaw, Obstacles, Params.RangeMax, 0, Scan);

	if (NoiseStdM > 0.0 || DropoutProb > 0.0)
	{
		FRandomStream Rng(Seed * 1000003 + StepIndex * 7919 + 17);
		for (int32 i = 0; i < Scan.Ranges.Num(); ++i)
		{
			float& R = Scan.Ranges[i];
			if (!FMath::IsFinite(R))
			{
				continue;
			}
			if (DropoutProb > 0.0 && Rng.FRand() < DropoutProb)
			{
				R = std::numeric_limits<float>::infinity();
				continue;
			}
			if (NoiseStdM > 0.0)
			{
				const double U1 = FMath::Max(1e-7, static_cast<double>(Rng.FRand()));
				const double U2 = static_cast<double>(Rng.FRand());
				const double Z = FMath::Sqrt(-2.0 * FMath::Loge(U1)) * FMath::Cos(2.0 * UE_PI * U2);
				R = static_cast<float>(FMath::Clamp(static_cast<double>(R) + NoiseStdM * Z, Params.RangeMin, Params.RangeMax));
			}
		}
	}

	OutCount = Scan.Ranges.Num();
	if (OutCount > 0)
	{
		OutRangesF32.SetNumUninitialized(OutCount * sizeof(float));
		FMemory::Memcpy(OutRangesF32.GetData(), Scan.Ranges.GetData(), OutCount * sizeof(float));
	}
}

void AMiniCarPawn::SetDeterministicCapture(bool bDeterministic)
{
	if (!FrontCapture)
	{
		return;
	}
	// Preserve rendering state so UE5 EyeAdaptation / AutoExposureBias remains initialized across captures
	FrontCapture->bAlwaysPersistRenderingState = true;
	FrontCapture->ShowFlags.SetTemporalAA(!bDeterministic);
	FrontCapture->ShowFlags.SetAntiAliasing(!bDeterministic);
	FrontCapture->ShowFlags.SetMotionBlur(!bDeterministic);
}

void AMiniCarPawn::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	APlayerController* PlayerController = Cast<APlayerController>(GetController());
	if (PlayerController && PlayerController->IsLocalController())
	{
		HandleKeys(PlayerController);
	}

	switch (Control)
	{
	case EMiniCarControl::Manual:
		Movement->SetCommand(PlayerController ? ReadManualCommand(PlayerController) : FTwinVehicleCommand());
		break;
	case EMiniCarControl::Autopilot:
		if (const ATrackBuilder* TrackActor = Track.Get(); TrackActor && TrackActor->IsLoaded() && TrackActor->GetTrack().Roads.Num() > 0)
		{
			Movement->SetCommand(TrackAutopilot::Compute(TrackActor->GetTrack().Roads[0], Movement->GetState(), Config.Dynamics, Config.Autopilot));
		}
		break;
	case EMiniCarControl::External:
		break;
	}

	UpdateWheels();
	UpdateProgress();
}

void AMiniCarPawn::HandleKeys(APlayerController* PlayerController)
{
	if (PlayerController->WasInputKeyJustPressed(EKeys::C))
	{
		SetView(View == EMiniCarView::Chase ? EMiniCarView::Front : (View == EMiniCarView::Front ? EMiniCarView::Top : EMiniCarView::Chase));
	}
	if (PlayerController->WasInputKeyJustPressed(EKeys::P))
	{
		Control = Control == EMiniCarControl::Autopilot ? EMiniCarControl::Manual : EMiniCarControl::Autopilot;
	}
	if (PlayerController->WasInputKeyJustPressed(EKeys::R))
	{
		ResetToSpawn();
	}
}

FTwinVehicleCommand AMiniCarPawn::ReadManualCommand(const APlayerController* PlayerController) const
{
	auto Down = [PlayerController](const FKey& Key) { return PlayerController->IsInputKeyDown(Key) ? 1.0 : 0.0; };
	const double Throttle = FMath::Clamp(
		Down(EKeys::W) + Down(EKeys::Up) - Down(EKeys::S) - Down(EKeys::Down)
			+ PlayerController->GetInputAnalogKeyState(EKeys::Gamepad_RightTriggerAxis) - PlayerController->GetInputAnalogKeyState(EKeys::Gamepad_LeftTriggerAxis),
		-1.0, 1.0);
	// left is positive steering (ROS convention)
	const double Steer = FMath::Clamp(
		Down(EKeys::A) + Down(EKeys::Left) - Down(EKeys::D) - Down(EKeys::Right) - PlayerController->GetInputAnalogKeyState(EKeys::Gamepad_LeftX),
		-1.0, 1.0);

	FTwinVehicleCommand Command;
	Command.Speed = Throttle >= 0.0 ? Throttle * Config.ManualForwardSpeed : Throttle * Config.ManualReverseSpeed;
	Command.SteerAngle = Steer * Config.Dynamics.MaxSteerRad();
	return Command;
}

void AMiniCarPawn::SetView(EMiniCarView NewView)
{
	View = NewView;
	FrontCamera->SetActive(View == EMiniCarView::Front);
	ChaseCamera->SetActive(View != EMiniCarView::Front);
	if (APlayerController* PlayerController = Cast<APlayerController>(GetController()))
	{
		AActor* Target = (View == EMiniCarView::Top && Track.IsValid()) ? static_cast<AActor*>(Track.Get()) : static_cast<AActor*>(this);
		PlayerController->SetViewTarget(Target);
	}
	UE_LOG(LogMiniCarTwin, Verbose, TEXT("View: %s"), ViewName(View));
}

void AMiniCarPawn::ResetToSpawn()
{
	FTrackPose2D Pose;
	if (const ATrackBuilder* TrackActor = Track.Get(); TrackActor && TrackActor->GetSpawnPose(Pose))
	{
		FTwinVehicleState State;
		State.X = Pose.X;
		State.Y = Pose.Y;
		State.Yaw = Pose.Heading;
		Movement->ResetState(State);
		Movement->SetCommand(FTwinVehicleCommand());
	}
	Progress = 0.0;
	bHasStation = false;
}

bool AMiniCarPawn::GetRoadProjection(FTrackProjection& OutProjection) const
{
	const ATrackBuilder* TrackActor = Track.Get();
	if (!TrackActor || !TrackActor->IsLoaded() || TrackActor->GetTrack().Roads.Num() == 0)
	{
		return false;
	}
	const FTwinVehicleState State = Movement->GetState();
	OutProjection = TrackActor->GetTrack().Roads[0].Project(State.X, State.Y);
	return true;
}

void AMiniCarPawn::UpdateWheels()
{
	const double SteerDeg = FMath::RadiansToDegrees(Movement->GetState().SteerAngle);
	const FRotator Steered(0.0, -SteerDeg, 90.0); // roll aligns the cylinder with the axle, then yaw steers (Unreal yaw = -ROS yaw)
	WheelFrontLeft->SetRelativeRotation(Steered);
	WheelFrontRight->SetRelativeRotation(Steered);
}

void AMiniCarPawn::UpdateProgress()
{
	FTrackProjection Projection;
	if (!GetRoadProjection(Projection))
	{
		return;
	}
	const FTrackRoad& Road = Track->GetTrack().Roads[0];
	if (bHasStation)
	{
		Progress += Road.StationDelta(LastStation, Projection.Station);
	}
	LastStation = Projection.Station;
	bHasStation = true;
}
