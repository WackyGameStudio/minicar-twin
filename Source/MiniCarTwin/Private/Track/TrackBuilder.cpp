#include "Track/TrackBuilder.h"

#include "Camera/CameraComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/PostProcessVolume.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "EngineUtils.h"
#include "HAL/FileManager.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "MiniCarTwin.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "ProceduralMeshComponent.h"
#include "Track/TrackTexture.h"
#include "TwinFrames.h"
#include "TwinJson.h"

namespace
{
	const TCHAR* MatMaterialPath = TEXT("/Game/TwinTrack/Materials/M_TrackMat.M_TrackMat");
	const TCHAR* ProxyMaterialPath = TEXT("/Game/TwinTrack/Materials/M_Proxy.M_Proxy");
	const TCHAR* FallbackProxyMaterialPath = TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial");

	UStaticMesh* EngineMesh(const TCHAR* Name)
	{
		return LoadObject<UStaticMesh>(nullptr, *FString::Printf(TEXT("/Engine/BasicShapes/%s.%s"), Name, Name));
	}

	namespace Colors
	{
		const FLinearColor Pole(0.18f, 0.18f, 0.19f);
		const FLinearColor Housing(0.04f, 0.04f, 0.045f);
		const FLinearColor LampRed(0.9f, 0.04f, 0.03f);
		const FLinearColor LampGreen(0.05f, 0.75f, 0.2f);
		const FLinearColor SignRed(0.62f, 0.03f, 0.03f);
		const FLinearColor SignBlue(0.02f, 0.12f, 0.55f);
		const FLinearColor Hazard(0.95f, 0.35f, 0.02f);
		const FLinearColor Car(0.05f, 0.2f, 0.6f);
	}
}

ATrackBuilder::ATrackBuilder()
{
	PrimaryActorTick.bCanEverTick = false;

	TrackRoot = CreateDefaultSubobject<USceneComponent>(TEXT("TrackRoot"));
	TrackRoot->SetMobility(EComponentMobility::Movable);
	RootComponent = TrackRoot;

	OverviewCamera = CreateDefaultSubobject<UCameraComponent>(TEXT("OverviewCamera"));
	OverviewCamera->SetupAttachment(TrackRoot);
	OverviewCamera->SetRelativeLocation(FVector(0.0, 0.0, 1000.0));
	OverviewCamera->SetRelativeRotation(FRotator(-90.0, -90.0, 0.0)); // looking down, track +y (north) up on screen
	OverviewCamera->SetFieldOfView(60.0f);

	MatMaterial = TSoftObjectPtr<UMaterialInterface>(FSoftObjectPath(MatMaterialPath));
	ProxyMaterial = TSoftObjectPtr<UMaterialInterface>(FSoftObjectPath(ProxyMaterialPath));
}

void ATrackBuilder::PostInitializeComponents()
{
	Super::PostInitializeComponents();
	if (const UWorld* World = GetWorld(); World && World->IsGameWorld())
	{
		Rebuild();
	}
}

void ATrackBuilder::ApplyCommandLine()
{
	if (bCommandLineApplied)
	{
		return;
	}
	bCommandLineApplied = true;
	const UWorld* World = GetWorld();
	if (!World || !World->IsGameWorld())
	{
		return;
	}
	FString Value;
	if (FParse::Value(FCommandLine::Get(), TEXT("TrackLayout="), Value))
	{
		LayoutFile = Value.EndsWith(TEXT(".json")) ? Value : FString::Printf(TEXT("tracks/layouts/%s.json"), *Value);
	}
	if (FParse::Value(FCommandLine::Get(), TEXT("TrackStyle="), Value))
	{
		StyleId = Value;
	}
}

bool ATrackBuilder::EnsureLoaded()
{
	if (bLoaded)
	{
		return true;
	}
	ApplyCommandLine();
	const FString Path = TwinPaths::ResolveProjectPath(LayoutFile);
	FString Error;
	if (!FTrackDefinition::LoadFromFile(Path, Track, Error))
	{
		Status = Error;
		UE_LOG(LogMiniCarTwin, Error, TEXT("Track layout failed to load:\n%s"), *Error);
		return false;
	}
	if (!GetActorScale3D().Equals(FVector::OneVector))
	{
		UE_LOG(LogMiniCarTwin, Warning, TEXT("%s is scaled; the track frame assumes an unscaled actor"), *GetName());
	}
	ActiveStyleId = StyleId;
	bLoaded = true;
	return true;
}

void ATrackBuilder::Rebuild()
{
	ClearBuilt();
	bLoaded = false;
	bBuilt = false;
	Status.Reset();
	if (!EnsureLoaded())
	{
		return;
	}

	BuildFloorAndWalls();
	BuildMat();
	BuildProps();
	SetTrafficLightState(ActiveTrafficLightState);
	PlaceOverviewCamera();
	bBuilt = true;
	if (Status.IsEmpty())
	{
		Status = TEXT("ok");
	}
	UE_LOG(LogMiniCarTwin, Log, TEXT("Track '%s' / style '%s' built from %s: %d road(s), %d prop(s). Status: %s"),
		*Track.Id, *ActiveStyleId, *TwinPaths::ProjectRelative(Track.SourcePath), Track.Roads.Num(), Track.Props.Num(), *Status);
}

void ATrackBuilder::ClearBuilt()
{
	LampRedMaterials.Reset();
	LampGreenMaterials.Reset();
	StaticHazardComponents.Reset();
	if (IsValid(DynamicHazardMesh))
	{
		RemoveInstanceComponent(DynamicHazardMesh);
		DynamicHazardMesh->DestroyComponent();
	}
	DynamicHazardMesh = nullptr;
	DynamicHazardPose.Reset();

	for (UActorComponent* Component : BuiltComponents)
	{
		if (IsValid(Component))
		{
			RemoveInstanceComponent(Component);
			Component->DestroyComponent();
		}
	}
	BuiltComponents.Reset();
}

void ATrackBuilder::AddWarning(const FString& Message)
{
	UE_LOG(LogMiniCarTwin, Warning, TEXT("Track: %s"), *Message);
	Status = Status.IsEmpty() ? Message : Status + TEXT("; ") + Message;
}

UMaterialInterface* ATrackBuilder::ResolveProxyMaterial()
{
	if (!CachedProxyMaterial)
	{
		CachedProxyMaterial = ProxyMaterial.LoadSynchronous();
		if (!CachedProxyMaterial)
		{
			CachedProxyMaterial = LoadObject<UMaterialInterface>(nullptr, FallbackProxyMaterialPath);
		}
	}
	return CachedProxyMaterial;
}

UStaticMeshComponent* ATrackBuilder::AddMesh(UStaticMesh* Mesh, const FTransform& Relative, const FLinearColor& Color, const FName& Name)
{
	if (!Mesh)
	{
		return nullptr;
	}
	UStaticMeshComponent* Component = NewObject<UStaticMeshComponent>(this, MakeUniqueObjectName(this, UStaticMeshComponent::StaticClass(), Name), RF_Transient);
	Component->SetMobility(EComponentMobility::Movable);
	Component->SetStaticMesh(Mesh);
	Component->SetupAttachment(TrackRoot);
	Component->SetRelativeTransform(Relative);
	Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	if (UMaterialInterface* Base = ResolveProxyMaterial())
	{
		UMaterialInstanceDynamic* Material = UMaterialInstanceDynamic::Create(Base, Component);
		Material->SetVectorParameterValue(TEXT("Color"), Color);
		Component->SetMaterial(0, Material);
	}
	Component->RegisterComponent();
	AddInstanceComponent(Component);
	BuiltComponents.Add(Component);
	return Component;
}

void ATrackBuilder::BuildFloorAndWalls()
{
	// floor slightly below the mat so they never z-fight
	AddMesh(EngineMesh(TEXT("Plane")), FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, -0.5), FVector(FloorSize, FloorSize, 1.0)), FloorColor, TEXT("Floor"));

	// BasicShapes cube is 1 m, so the scale is the size in metres; inner wall faces sit on the mat edges
	const double W = Track.MatSize.X, H = Track.MatSize.Y, T = Track.WallThickness, Height = Track.WallHeight;
	struct FWall
	{
		double X, Y, SizeX, SizeY;
		const TCHAR* Name;
	};
	const FWall Walls[] = {
		{0.0, 0.5 * H + 0.5 * T, W + 2.0 * T, T, TEXT("WallNorth")},
		{0.0, -0.5 * H - 0.5 * T, W + 2.0 * T, T, TEXT("WallSouth")},
		{0.5 * W + 0.5 * T, 0.0, T, H, TEXT("WallEast")},
		{-0.5 * W - 0.5 * T, 0.0, T, H, TEXT("WallWest")},
	};
	UStaticMesh* Cube = EngineMesh(TEXT("Cube"));
	for (const FWall& Wall : Walls)
	{
		AddMesh(Cube, FTransform(FRotator::ZeroRotator, TwinFrames::RosToUePosition(FVector(Wall.X, Wall.Y, 0.5 * Height)), FVector(Wall.SizeX, Wall.SizeY, Height)),
			WallColor, Wall.Name);
	}
}

void ATrackBuilder::BuildMat()
{
	const double HalfW = 50.0 * Track.MatSize.X;
	const double HalfH = 50.0 * Track.MatSize.Y;

	UProceduralMeshComponent* Mesh = NewObject<UProceduralMeshComponent>(this, TEXT("Mat"), RF_Transient);
	Mesh->SetMobility(EComponentMobility::Movable);
	Mesh->SetupAttachment(TrackRoot);
	Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);

	// UE local (X, Y) = (100 x, -100 y): the texture's top-left pixel (north-west corner) is UE (-HalfW, -HalfH).
	const TArray<FVector> Vertices = {FVector(-HalfW, -HalfH, 0.0), FVector(HalfW, -HalfH, 0.0), FVector(HalfW, HalfH, 0.0), FVector(-HalfW, HalfH, 0.0)};
	const TArray<int32> Triangles = {0, 3, 1, 1, 3, 2}; // counter-clockwise seen from +Z in UE's left-handed frame: faces up
	TArray<FVector> Normals;
	Normals.Init(FVector::UpVector, 4);
	const TArray<FVector2D> UVs = {FVector2D(0.0, 0.0), FVector2D(1.0, 0.0), FVector2D(1.0, 1.0), FVector2D(0.0, 1.0)};
	TArray<FProcMeshTangent> Tangents;
	Tangents.Init(FProcMeshTangent(1.0f, 0.0f, 0.0f), 4);
	Mesh->CreateMeshSection(0, Vertices, Triangles, Normals, UVs, TArray<FColor>(), Tangents, false);
	Mesh->RegisterComponent();
	AddInstanceComponent(Mesh);
	BuiltComponents.Add(Mesh);

	UMaterialInterface* Base = MatMaterial.LoadSynchronous();
	if (!Base)
	{
		AddWarning(TEXT("mat material missing; run Scripts/Editor/create_track_assets.py"));
		Base = UMaterial::GetDefaultMaterial(MD_Surface);
	}
	UMaterialInstanceDynamic* Material = UMaterialInstanceDynamic::Create(Base, Mesh);
	Mesh->SetMaterial(0, Material);

	const FString BakeDir = TwinPaths::ResolveProjectPath(FPaths::Combine(BakedTracksDir, Track.Id, ActiveStyleId));
	const FString TexturePath = FPaths::Combine(BakeDir, TEXT("mat_rgb.png"));
	if (!FPaths::FileExists(TexturePath))
	{
		AddWarning(FString::Printf(TEXT("mat texture not baked; in python/ run: uv run python -m minicar_twin.track bake --layout %s --style %s"), *Track.Id, *ActiveStyleId));
		return;
	}
	CheckBake(BakeDir);

	const FString Key = FString::Printf(TEXT("%s|%lld"), *TexturePath, IFileManager::Get().GetTimeStamp(*TexturePath).GetTicks());
	if (!MatTexture || Key != MatTextureKey)
	{
		const double Started = FPlatformTime::Seconds();
		FString Error;
		MatTexture = MiniCarTrackTexture::LoadPng(TexturePath, true, Error);
		MatTextureKey = MatTexture ? Key : FString();
		if (!MatTexture)
		{
			AddWarning(Error);
			return;
		}
		UE_LOG(LogMiniCarTwin, Log, TEXT("Loaded mat texture %s (%dx%d, %d mips) in %.2f s"), *TwinPaths::ProjectRelative(TexturePath),
			MatTexture->GetSizeX(), MatTexture->GetSizeY(), MatTexture->GetNumMips(), FPlatformTime::Seconds() - Started);
	}
	Material->SetTextureParameterValue(TEXT("BaseTexture"), MatTexture);
}

void ATrackBuilder::CheckBake(const FString& BakeDir)
{
	const FString BakePath = FPaths::Combine(BakeDir, TEXT("bake.json"));
	FTwinJsonReader Reader(TwinPaths::ProjectRelative(BakePath));
	const TSharedPtr<FJsonObject> Root = Reader.LoadFile(BakePath);
	if (!Root.IsValid())
	{
		AddWarning(Reader.ErrorSummary());
		return;
	}
	const FString BakedSha1 = Reader.String(Reader.Object(Root, TEXT("layout"), TEXT("$")), TEXT("sha1"), TEXT("$.layout"), FString());
	if (!BakedSha1.Equals(Track.SourceSha1, ESearchCase::IgnoreCase))
	{
		AddWarning(TEXT("mat texture is stale: the layout changed after it was baked (re-run the bake)"));
	}
}

void ATrackBuilder::BuildProps()
{
	UStaticMesh* Cube = EngineMesh(TEXT("Cube"));
	UStaticMesh* Cylinder = EngineMesh(TEXT("Cylinder"));
	UStaticMesh* Sphere = EngineMesh(TEXT("Sphere"));

	for (const FTrackProp& Prop : Track.Props)
	{
		FTrackPose2D Pose;
		if (!Track.Resolve(Prop.Placement, Pose))
		{
			continue;
		}
		// prop frame: X faces the traffic it is meant for, Z up; parts in centimetres, scale in metres (BasicShapes are 1 m)
		const FTransform PropToTrack = TwinFrames::RosPlanarToUeTransform(Pose.X, Pose.Y, Pose.Heading);
		auto Part = [&](UStaticMesh* Mesh, const FVector& Location, const FRotator& Rotation, const FVector& Scale, const FLinearColor& Color, const TCHAR* Suffix) -> UStaticMeshComponent*
		{
			return AddMesh(Mesh, FTransform(Rotation, Location, Scale) * PropToTrack, Color, FName(*FString::Printf(TEXT("%s_%s"), *Prop.Id, Suffix)));
		};

		if (Prop.Type == TEXT("traffic_light"))
		{
			Part(Cylinder, FVector(0.0, 0.0, 17.5), FRotator::ZeroRotator, FVector(0.024, 0.024, 0.35), Colors::Pole, TEXT("Pole"));
			Part(Cube, FVector(0.0, 0.0, 41.5), FRotator::ZeroRotator, FVector(0.04, 0.06, 0.13), Colors::Housing, TEXT("Housing"));
			if (UStaticMeshComponent* RedComp = Part(Sphere, FVector(2.2, 0.0, 44.5), FRotator::ZeroRotator, FVector(0.04), Colors::LampRed, TEXT("LampRed")))
			{
				if (UMaterialInstanceDynamic* Mat = Cast<UMaterialInstanceDynamic>(RedComp->GetMaterial(0)))
				{
					LampRedMaterials.Add(Mat);
				}
			}
			if (UStaticMeshComponent* GreenComp = Part(Sphere, FVector(2.2, 0.0, 38.5), FRotator::ZeroRotator, FVector(0.04), Colors::LampGreen, TEXT("LampGreen")))
			{
				if (UMaterialInstanceDynamic* Mat = Cast<UMaterialInstanceDynamic>(GreenComp->GetMaterial(0)))
				{
					LampGreenMaterials.Add(Mat);
				}
			}
		}
		else if (Prop.Type == TEXT("sign_stop") || Prop.Type == TEXT("sign_left"))
		{
			const FLinearColor Face = Prop.Type == TEXT("sign_stop") ? Colors::SignRed : Colors::SignBlue;
			Part(Cylinder, FVector(0.0, 0.0, 14.0), FRotator::ZeroRotator, FVector(0.016, 0.016, 0.28), Colors::Pole, TEXT("Pole"));
			Part(Cylinder, FVector(1.0, 0.0, 36.0), FRotator(90.0, 0.0, 0.0), FVector(0.16, 0.16, 0.01), Face, TEXT("Face"));
		}
		else if (Prop.Type == TEXT("hazard"))
		{
			if (UStaticMeshComponent* HazComp = Part(Cube, FVector(0.0, 0.0, 5.0), FRotator::ZeroRotator, FVector(0.10), Colors::Hazard, TEXT("Body")))
			{
				StaticHazardComponents.Add(HazComp);
			}
		}
		else if (Prop.Type == TEXT("car"))
		{
			Part(Cube, FVector(0.0, 0.0, 9.0), FRotator::ZeroRotator, FVector(0.44, 0.20, 0.12), Colors::Car, TEXT("Body"));
		}
		else
		{
			AddWarning(FString::Printf(TEXT("prop '%s' has unknown type '%s'"), *Prop.Id, *Prop.Type));
		}
	}
}

void ATrackBuilder::PlaceOverviewCamera()
{
	const double Fov = 60.0;
	const double Aspect = 16.0 / 9.0;
	const double Margin = 0.4;
	const double TanHalf = FMath::Tan(FMath::DegreesToRadians(0.5 * Fov));
	const double Height = FMath::Max((0.5 * Track.MatSize.X + Margin) / TanHalf, (0.5 * Track.MatSize.Y + Margin) / (TanHalf / Aspect));
	OverviewCamera->SetFieldOfView(Fov);
	OverviewCamera->SetRelativeLocation(FVector(0.0, 0.0, Height * TwinFrames::CentimetersPerMeter));
}

FTransform ATrackBuilder::TrackPoseToWorld(const FTrackPose2D& Pose, double Z) const
{
	return TwinFrames::RosPlanarToUeTransform(Pose.X, Pose.Y, Pose.Heading, Z) * GetActorTransform();
}

bool ATrackBuilder::GetSpawnPose(FTrackPose2D& OutPose) const
{
	return bLoaded && Track.Resolve(Track.Spawn, OutPose);
}

FTransform ATrackBuilder::GetSpawnTransform() const
{
	FTrackPose2D Pose;
	return GetSpawnPose(Pose) ? TrackPoseToWorld(Pose) : GetActorTransform();
}

bool ATrackBuilder::IsInsideArena(const FTrackPose2D& Pose, double Front, double Rear, double HalfWidth) const
{
	const double C = FMath::Cos(Pose.Heading), S = FMath::Sin(Pose.Heading);
	const FVector2D Corners[] = {{Front, HalfWidth}, {Front, -HalfWidth}, {-Rear, HalfWidth}, {-Rear, -HalfWidth}};
	for (const FVector2D& Corner : Corners)
	{
		const double X = Pose.X + Corner.X * C - Corner.Y * S;
		const double Y = Pose.Y + Corner.X * S + Corner.Y * C;
		if (!Track.IsInsideMat(X, Y))
		{
			return false;
		}
	}
	return true;
}

void ATrackBuilder::ApplyLayoutAndStyle(const FString& NewLayoutIdOrPath, const FString& NewStyleId)
{
	const FString TargetLayout = NewLayoutIdOrPath.IsEmpty()
		? LayoutFile
		: (NewLayoutIdOrPath.EndsWith(TEXT(".json")) ? NewLayoutIdOrPath : FString::Printf(TEXT("tracks/layouts/%s.json"), *NewLayoutIdOrPath));
	const FString TargetStyle = NewStyleId.IsEmpty() ? StyleId : NewStyleId;

	if (bBuilt && LayoutFile == TargetLayout && ActiveStyleId == TargetStyle)
	{
		return;
	}
	LayoutFile = TargetLayout;
	StyleId = TargetStyle;
	Rebuild();
}

void ATrackBuilder::SetTrafficLightState(const FString& NewState)
{
	const bool bRed = NewState.Equals(TEXT("red"), ESearchCase::IgnoreCase);
	ActiveTrafficLightState = bRed ? TEXT("red") : TEXT("green");

	const FLinearColor RedBase = bRed ? Colors::LampRed : FLinearColor(0.08f, 0.015f, 0.015f);
	const FLinearColor RedEmissive = bRed ? FLinearColor(12.0f, 0.4f, 0.25f) : FLinearColor::Black;
	const FLinearColor GreenBase = !bRed ? Colors::LampGreen : FLinearColor(0.015f, 0.08f, 0.025f);
	const FLinearColor GreenEmissive = !bRed ? FLinearColor(0.3f, 10.0f, 1.5f) : FLinearColor::Black;

	for (UMaterialInstanceDynamic* Mat : LampRedMaterials)
	{
		if (IsValid(Mat))
		{
			Mat->SetVectorParameterValue(TEXT("Color"), RedBase);
			Mat->SetVectorParameterValue(TEXT("Emissive"), RedEmissive);
		}
	}
	for (UMaterialInstanceDynamic* Mat : LampGreenMaterials)
	{
		if (IsValid(Mat))
		{
			Mat->SetVectorParameterValue(TEXT("Color"), GreenBase);
			Mat->SetVectorParameterValue(TEXT("Emissive"), GreenEmissive);
		}
	}
}

void ATrackBuilder::SetHazardState(bool bUseOverride, bool bEnabled, double StationM, double LateralM)
{
	bHazardOverride = bUseOverride;
	bHazardOverrideEnabled = bEnabled;

	if (!bUseOverride)
	{
		for (UStaticMeshComponent* Comp : StaticHazardComponents)
		{
			if (IsValid(Comp))
			{
				Comp->SetVisibility(true);
			}
		}
		if (IsValid(DynamicHazardMesh))
		{
			DynamicHazardMesh->SetVisibility(false);
		}
		DynamicHazardPose.Reset();
		return;
	}

	// Hide static hazards if placing a dynamic one or disabling all hazards
	const bool bShowStaticOnly = bEnabled && StationM < 0.0 && StaticHazardComponents.Num() > 0;
	for (UStaticMeshComponent* Comp : StaticHazardComponents)
	{
		if (IsValid(Comp))
		{
			Comp->SetVisibility(bShowStaticOnly);
		}
	}

	if (!bEnabled || bShowStaticOnly || Track.Roads.Num() == 0)
	{
		if (IsValid(DynamicHazardMesh))
		{
			DynamicHazardMesh->SetVisibility(false);
		}
		DynamicHazardPose.Reset();
		return;
	}

	const FTrackRoad& Road = Track.Roads[0];
	FTrackPose2D Pose = Road.PoseAt(Road.WrapStation(StationM)).Offset(LateralM);
	Pose.Heading += UE_PI;
	DynamicHazardPose = Pose;

	const FTransform PropToTrack = TwinFrames::RosPlanarToUeTransform(Pose.X, Pose.Y, Pose.Heading);
	const FTransform Rel = FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 5.0), FVector(0.10)) * PropToTrack;

	if (!IsValid(DynamicHazardMesh))
	{
		if (UStaticMesh* Cube = EngineMesh(TEXT("Cube")))
		{
			DynamicHazardMesh = NewObject<UStaticMeshComponent>(this, MakeUniqueObjectName(this, UStaticMeshComponent::StaticClass(), TEXT("DynamicHazard")), RF_Transient);
			DynamicHazardMesh->SetMobility(EComponentMobility::Movable);
			DynamicHazardMesh->SetStaticMesh(Cube);
			DynamicHazardMesh->SetupAttachment(TrackRoot);
			DynamicHazardMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
			if (UMaterialInterface* Base = ResolveProxyMaterial())
			{
				UMaterialInstanceDynamic* Material = UMaterialInstanceDynamic::Create(Base, DynamicHazardMesh);
				Material->SetVectorParameterValue(TEXT("Color"), Colors::Hazard);
				DynamicHazardMesh->SetMaterial(0, Material);
			}
			DynamicHazardMesh->RegisterComponent();
			AddInstanceComponent(DynamicHazardMesh);
		}
	}
	if (IsValid(DynamicHazardMesh))
	{
		DynamicHazardMesh->SetRelativeTransform(Rel);
		DynamicHazardMesh->SetVisibility(true);
	}
}

void ATrackBuilder::GetActiveHazardPoses(TArray<FTrackPose2D>& OutPoses) const
{
	OutPoses.Reset();
	if (!bLoaded)
	{
		return;
	}
	if (!bHazardOverride)
	{
		for (const FTrackProp& Prop : Track.Props)
		{
			if (Prop.Type == TEXT("hazard"))
			{
				FTrackPose2D Pose;
				if (Track.Resolve(Prop.Placement, Pose))
				{
					OutPoses.Add(Pose);
				}
			}
		}
		return;
	}
	if (!bHazardOverrideEnabled)
	{
		return;
	}
	if (DynamicHazardPose.IsSet())
	{
		OutPoses.Add(DynamicHazardPose.GetValue());
	}
	else
	{
		for (const FTrackProp& Prop : Track.Props)
		{
			if (Prop.Type == TEXT("hazard"))
			{
				FTrackPose2D Pose;
				if (Track.Resolve(Prop.Placement, Pose))
				{
					OutPoses.Add(Pose);
				}
			}
		}
	}
}

void ATrackBuilder::ApplyDomainRandomization(double SunPitchDeg, double SunYawDeg, double ExposureEv)
{
	UWorld* World = GetWorld();
	if (!World)
	{
		return;
	}
	for (TActorIterator<ADirectionalLight> It(World); It; ++It)
	{
		It->SetActorRotation(FRotator(SunPitchDeg, SunYawDeg, 0.0));
	}
	for (TActorIterator<APostProcessVolume> It(World); It; ++It)
	{
		It->Settings.bOverride_AutoExposureBias = true;
		It->Settings.AutoExposureBias = static_cast<float>(-ExposureEv);
	}
}

void ATrackBuilder::GetStaticScanObstacles(TArray<FTwinScanObstacle>& OutObstacles) const
{
	OutObstacles.Reset();
	if (!bLoaded)
	{
		return;
	}
	const double W = Track.MatSize.X;
	const double H = Track.MatSize.Y;
	const double T = Track.WallThickness;
	OutObstacles.Add(FTwinScanObstacle::MakeBox(FVector2D(0.0, 0.5 * H + 0.5 * T), FVector2D(0.5 * (W + 2.0 * T), 0.5 * T), 0.0, 1));
	OutObstacles.Add(FTwinScanObstacle::MakeBox(FVector2D(0.0, -0.5 * H - 0.5 * T), FVector2D(0.5 * (W + 2.0 * T), 0.5 * T), 0.0, 2));
	OutObstacles.Add(FTwinScanObstacle::MakeBox(FVector2D(0.5 * W + 0.5 * T, 0.0), FVector2D(0.5 * T, 0.5 * H), 0.0, 3));
	OutObstacles.Add(FTwinScanObstacle::MakeBox(FVector2D(-0.5 * W - 0.5 * T, 0.0), FVector2D(0.5 * T, 0.5 * H), 0.0, 4));

	for (int32 Idx = 0; Idx < Track.Props.Num(); ++Idx)
	{
		const FTrackProp& Prop = Track.Props[Idx];
		if (Prop.Type == TEXT("hazard"))
		{
			continue;
		}
		FTrackPose2D Pose;
		if (Track.Resolve(Prop.Placement, Pose))
		{
			OutObstacles.Add(FTwinScanObstacle::MakeCircle(FVector2D(Pose.X, Pose.Y), 0.025, 50 + Idx));
		}
	}

	TArray<FTrackPose2D> Hazards;
	GetActiveHazardPoses(Hazards);
	for (int32 Idx = 0; Idx < Hazards.Num(); ++Idx)
	{
		OutObstacles.Add(FTwinScanObstacle::MakeBox(FVector2D(Hazards[Idx].X, Hazards[Idx].Y), FVector2D(0.055, 0.055), Hazards[Idx].Heading, 100 + Idx));
	}
}

void ATrackBuilder::SyncDynamicNpcMeshes(const TArray<FDynamicNpcActor>& Npcs)
{
	UStaticMesh* Cube = EngineMesh(TEXT("Cube"));
	UStaticMesh* Cylinder = EngineMesh(TEXT("Cylinder"));
	UMaterialInterface* Base = ResolveProxyMaterial();

	while (DynamicNpcMeshes.Num() < Npcs.Num())
	{
		UStaticMeshComponent* Comp = NewObject<UStaticMeshComponent>(
			this,
			MakeUniqueObjectName(this, UStaticMeshComponent::StaticClass(), TEXT("DynamicNpc")),
			RF_Transient);
		Comp->SetMobility(EComponentMobility::Movable);
		Comp->SetupAttachment(TrackRoot);
		Comp->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		if (Base)
		{
			UMaterialInstanceDynamic* Mat = UMaterialInstanceDynamic::Create(Base, Comp);
			Comp->SetMaterial(0, Mat);
		}
		Comp->RegisterComponent();
		AddInstanceComponent(Comp);
		DynamicNpcMeshes.Add(Comp);
	}

	for (int32 Idx = 0; Idx < DynamicNpcMeshes.Num(); ++Idx)
	{
		UStaticMeshComponent* Comp = DynamicNpcMeshes[Idx];
		if (!IsValid(Comp))
		{
			continue;
		}
		if (Idx >= Npcs.Num())
		{
			Comp->SetVisibility(false);
			continue;
		}
		const FDynamicNpcActor& Npc = Npcs[Idx];
		const bool bPed = (Npc.Kind == EDynamicNpcKind::Pedestrian);
		if (UStaticMesh* Desired = bPed ? Cylinder : Cube)
		{
			if (Comp->GetStaticMesh() != Desired)
			{
				Comp->SetStaticMesh(Desired);
			}
		}
		if (UMaterialInstanceDynamic* Mat = Cast<UMaterialInstanceDynamic>(Comp->GetMaterial(0)))
		{
			Mat->SetVectorParameterValue(TEXT("Color"), bPed ? FLinearColor(0.95f, 0.80f, 0.05f) : Colors::Car);
		}
		const FTransform PoseTx = TwinFrames::RosPlanarToUeTransform(Npc.X, Npc.Y, Npc.Heading);
		const FVector Scale(Npc.LengthM, Npc.WidthM, Npc.HeightM);
		const FTransform Rel = FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 50.0 * Npc.HeightM), Scale) * PoseTx;
		Comp->SetRelativeTransform(Rel);
		Comp->SetVisibility(true);
	}
}
