#include "Components/StaticMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "ProceduralMeshComponent.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "Track/DynamicTraffic.h"
#include "Track/MiniCarReferee.h"
#include "Track/TrackAutopilot.h"
#include "Track/TrackBuilder.h"
#include "Track/TrackDefinition.h"
#include "TwinBicycleModel.h"
#include "TwinFrames.h"
#include "TwinJson.h"
#include "TwinScan2D.h"
#include "Vehicle/MiniCarVehicleConfig.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
	const TCHAR* RingLayout = TEXT("tracks/layouts/ring.json");
	const TCHAR* RingBake = TEXT("data/tracks/ring/default/bake.json");
	const TCHAR* VehicleConfig = TEXT("vehicles/minicar.json");
	constexpr EAutomationTestFlags TestFlags = EAutomationTestFlags::EditorContext | EAutomationTestFlags::ProductFilter;

	bool LoadRing(FAutomationTestBase& Test, FTrackDefinition& Out)
	{
		FString Error;
		if (!FTrackDefinition::LoadFromFile(TwinPaths::ResolveProjectPath(RingLayout), Out, Error))
		{
			Test.AddError(Error);
			return false;
		}
		return true;
	}

	/** Ring layout JSON with one edit applied, for negative tests. */
	FString EditedRing(const TFunction<void(const TSharedPtr<FJsonObject>&)>& Edit)
	{
		FString Text;
		FFileHelper::LoadFileToString(Text, *TwinPaths::ResolveProjectPath(RingLayout));
		TSharedPtr<FJsonObject> Root;
		FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root);
		Edit(Root);
		FString Out;
		FJsonSerializer::Serialize(Root.ToSharedRef(), TJsonWriterFactory<>::Create(&Out));
		return Out;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarTrackRingTest, "MiniCarTwin.Track.LoadsRingLayout", TestFlags)

bool FMiniCarTrackRingTest::RunTest(const FString& Parameters)
{
	FTrackDefinition Track;
	if (!LoadRing(*this, Track))
	{
		return false;
	}
	TestEqual(TEXT("id"), Track.Id, FString(TEXT("ring")));
	TestEqual(TEXT("sha1 of the file"), Track.SourceSha1.Len(), 40);
	const FTrackRoad* Road = Track.FindRoad(TEXT("main"));
	if (!TestNotNull(TEXT("main road"), Road))
	{
		return false;
	}
	TestEqual(TEXT("length = 2 (4 + 2) + 2 pi"), Road->Length(), 12.0 + 2.0 * UE_DOUBLE_PI, 1e-9);
	const FTrackPose2D End = Road->Segments.Last().PoseAt(Road->Segments.Last().Length);
	TestEqual(TEXT("closes in x"), End.X, -2.0, 1e-9);
	TestEqual(TEXT("closes in y"), End.Y, -2.0, 1e-9);

	FTrackPose2D Spawn;
	TestTrue(TEXT("spawn resolves"), Track.Resolve(Track.Spawn, Spawn));
	TestEqual(TEXT("spawn x"), Spawn.X, -1.6, 1e-9);
	TestEqual(TEXT("spawn y (right lane)"), Spawn.Y, -2.2, 1e-9);
	TestEqual(TEXT("spawn heading"), Spawn.Heading, 0.0, 1e-9);

	// projection inverts PoseAt + Offset everywhere on the paved surface
	for (int32 Index = 0; Index < 400; ++Index)
	{
		const double S = Road->Length() * (Index + 0.37) / 400.0;
		const double D = -Road->HalfWidth() + 2.0 * Road->HalfWidth() * ((Index * 7919) % 400) / 399.0;
		const FTrackPose2D Point = Road->PoseAt(S).Offset(D);
		const FTrackProjection Projection = Road->Project(Point.X, Point.Y);
		if (FMath::Abs(Road->StationDelta(S, Projection.Station)) > 1e-9 || FMath::Abs(Projection.Lateral - D) > 1e-9)
		{
			AddError(FString::Printf(TEXT("projection of s=%.4f d=%.4f gave s=%.6f d=%.6f"), S, D, Projection.Station, Projection.Lateral));
			return false;
		}
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarTrackBakeTest, "MiniCarTwin.Track.MatchesPythonBake", TestFlags)

bool FMiniCarTrackBakeTest::RunTest(const FString& Parameters)
{
	FTrackDefinition Track;
	if (!LoadRing(*this, Track))
	{
		return false;
	}
	const FString BakePath = TwinPaths::ResolveProjectPath(RingBake);
	if (!FPaths::FileExists(BakePath))
	{
		AddWarning(TEXT("ring/default is not baked; in python/ run: uv run python -m minicar_twin.track bake"));
		return true;
	}
	FTwinJsonReader R(RingBake);
	const TSharedPtr<FJsonObject> Root = R.LoadFile(BakePath);
	if (!Root.IsValid())
	{
		AddError(R.ErrorSummary());
		return false;
	}
	TestEqual(TEXT("bake was made from this layout file"), R.String(R.Object(Root, TEXT("layout"), TEXT("$")), TEXT("sha1"), TEXT("$.layout")), Track.SourceSha1);

	auto CheckPose = [this](const FString& What, const FTrackPose2D& Actual, double X, double Y, double HeadingDeg)
	{
		const double HeadingError = FMath::Abs(TwinFrames::WrapAngle(Actual.Heading - FMath::DegreesToRadians(HeadingDeg)));
		if (FMath::Abs(Actual.X - X) > 1e-6 || FMath::Abs(Actual.Y - Y) > 1e-6 || HeadingError > 1e-6)
		{
			AddError(FString::Printf(TEXT("%s: UE (%.6f, %.6f, %.4f deg) vs Python (%.6f, %.6f, %.4f deg)"),
				*What, Actual.X, Actual.Y, FMath::RadiansToDegrees(Actual.Heading), X, Y, HeadingDeg));
			return false;
		}
		return true;
	};

	int32 Samples = 0;
	for (const TSharedPtr<FJsonValue>& RoadValue : R.Array(Root, TEXT("roads"), TEXT("$")))
	{
		const TSharedPtr<FJsonObject> RoadObject = R.AsObject(RoadValue, TEXT("$.roads[]"));
		const FTrackRoad* Road = Track.FindRoad(R.String(RoadObject, TEXT("id"), TEXT("$.roads[]")));
		if (!TestNotNull(TEXT("baked road exists in the layout"), Road))
		{
			return false;
		}
		TestEqual(TEXT("road length"), Road->Length(), R.Number(RoadObject, TEXT("length"), TEXT("$.roads[]")), 1e-6);
		for (const TSharedPtr<FJsonValue>& SampleValue : R.Array(RoadObject, TEXT("samples"), TEXT("$.roads[]")))
		{
			const TSharedPtr<FJsonObject> Sample = R.AsObject(SampleValue, TEXT("$.roads[].samples[]"));
			const double S = R.Number(Sample, TEXT("s"), TEXT("sample"));
			if (!CheckPose(FString::Printf(TEXT("road %s s=%.2f"), *Road->Id, S), Road->PoseAt(S),
				R.Number(Sample, TEXT("x"), TEXT("sample")), R.Number(Sample, TEXT("y"), TEXT("sample")), R.Number(Sample, TEXT("heading_deg"), TEXT("sample"))))
			{
				return false;
			}
			++Samples;
		}
	}

	int32 Props = 0;
	for (const TSharedPtr<FJsonValue>& PropValue : R.Array(Root, TEXT("props"), TEXT("$")))
	{
		const TSharedPtr<FJsonObject> PropObject = R.AsObject(PropValue, TEXT("$.props[]"));
		const FString Id = R.String(PropObject, TEXT("id"), TEXT("$.props[]"));
		const FTrackProp* Prop = Track.Props.FindByPredicate([&Id](const FTrackProp& P) { return P.Id == Id; });
		FTrackPose2D Pose;
		if (!TestNotNull(*FString::Printf(TEXT("prop %s exists"), *Id), Prop) || !Track.Resolve(Prop->Placement, Pose))
		{
			return false;
		}
		if (!CheckPose(TEXT("prop ") + Id, Pose, R.Number(PropObject, TEXT("x"), Id), R.Number(PropObject, TEXT("y"), Id), R.Number(PropObject, TEXT("heading_deg"), Id)))
		{
			return false;
		}
		++Props;
	}

	FTrackPose2D Spawn;
	Track.Resolve(Track.Spawn, Spawn);
	const TSharedPtr<FJsonObject> SpawnObject = R.Object(Root, TEXT("spawn"), TEXT("$"));
	CheckPose(TEXT("spawn"), Spawn, R.Number(SpawnObject, TEXT("x"), TEXT("spawn")), R.Number(SpawnObject, TEXT("y"), TEXT("spawn")), R.Number(SpawnObject, TEXT("heading_deg"), TEXT("spawn")));
	TestFalse(TEXT("bake.json reads cleanly"), R.HasErrors());
	TestTrue(TEXT("bake has samples"), Samples > 50);
	AddInfo(FString::Printf(TEXT("%d road samples and %d props match the Python baker"), Samples, Props));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarTrackErrorsTest, "MiniCarTwin.Track.RejectsBadLayouts", TestFlags)

bool FMiniCarTrackErrorsTest::RunTest(const FString& Parameters)
{
	struct FCase
	{
		const TCHAR* Name;
		TFunction<void(const TSharedPtr<FJsonObject>&)> Edit;
		const TCHAR* Expected;
	};
	const FCase Cases[] = {
		{TEXT("unknown road"), [](const TSharedPtr<FJsonObject>& Root) { Root->GetArrayField(TEXT("stop_lines"))[0]->AsObject()->SetStringField(TEXT("road"), TEXT("nowhere")); }, TEXT("unknown road 'nowhere'")},
		{TEXT("open loop"), [](const TSharedPtr<FJsonObject>& Root) { Root->GetArrayField(TEXT("roads"))[0]->AsObject()->GetArrayField(TEXT("segments"))[0]->AsObject()->SetNumberField(TEXT("length"), 3.9); }, TEXT("marked closed")},
		{TEXT("version"), [](const TSharedPtr<FJsonObject>& Root) { Root->SetNumberField(TEXT("format_version"), 99); }, TEXT("unsupported version")},
		{TEXT("station"), [](const TSharedPtr<FJsonObject>& Root) { Root->GetArrayField(TEXT("props"))[0]->AsObject()->SetNumberField(TEXT("s"), 99.0); }, TEXT("outside road 'main'")},
	};
	for (const FCase& Case : Cases)
	{
		FTrackDefinition Track;
		FString Error;
		const bool bLoaded = FTrackDefinition::LoadFromString(EditedRing(Case.Edit), TEXT("ring.json"), Track, Error);
		TestFalse(FString::Printf(TEXT("%s is rejected"), Case.Name), bLoaded);
		TestTrue(FString::Printf(TEXT("%s error mentions '%s' (got: %s)"), Case.Name, Case.Expected, *Error), Error.Contains(Case.Expected));
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarVehicleConfigTest, "MiniCarTwin.Vehicle.LoadsConfig", TestFlags)

bool FMiniCarVehicleConfigTest::RunTest(const FString& Parameters)
{
	FMiniCarVehicleConfig Config;
	FString Error;
	if (!FMiniCarVehicleConfig::LoadFromFile(TwinPaths::ResolveProjectPath(VehicleConfig), Config, Error))
	{
		AddError(Error);
		return false;
	}
	TestEqual(TEXT("wheelbase"), Config.Dynamics.Wheelbase, 0.26);
	const FTwinCameraModel* Front = Config.FindCamera(TEXT("front"));
	if (!TestNotNull(TEXT("front camera"), Front))
	{
		return false;
	}
	TestEqual(TEXT("front camera HFOV"), Front->HorizontalFovDeg(), 90.0, 1e-9);
	TestTrue(TEXT("front camera looks down"), Front->MountTransformUe().GetRotation().GetForwardVector().Z < 0.0);
	TestEqual(TEXT("autopilot keeps the right lane"), Config.Autopilot.LateralOffset, -0.20);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarAutopilotLapTest, "MiniCarTwin.Autopilot.LapStaysInLane", TestFlags)

bool FMiniCarAutopilotLapTest::RunTest(const FString& Parameters)
{
	FTrackDefinition Track;
	FMiniCarVehicleConfig Config;
	FString Error;
	if (!LoadRing(*this, Track) || !FMiniCarVehicleConfig::LoadFromFile(TwinPaths::ResolveProjectPath(VehicleConfig), Config, Error))
	{
		AddError(Error);
		return false;
	}
	const FTrackRoad& Road = *Track.FindRoad(TEXT("main"));
	FTrackPose2D Spawn;
	Track.Resolve(Track.Spawn, Spawn);

	FTwinVehicleState State;
	State.X = Spawn.X;
	State.Y = Spawn.Y;
	State.Yaw = Spawn.Heading;
	const double Dt = 1.0 / Config.Dynamics.StepHz;
	double Progress = 0.0;
	double LastStation = Road.Project(State.X, State.Y).Station;
	double MaxLaneError = 0.0;
	double Time = 0.0;
	while (Progress < Road.Length() && Time < 60.0)
	{
		FTrackProjection Projection;
		const FTwinVehicleCommand Command = TrackAutopilot::Compute(Road, State, Config.Dynamics, Config.Autopilot, &Projection);
		MaxLaneError = FMath::Max(MaxLaneError, FMath::Abs(Projection.Lateral - Config.Autopilot.LateralOffset));
		State = TwinBicycle::Step(State, Command, Config.Dynamics, Dt);
		const double Station = Road.Project(State.X, State.Y).Station;
		Progress += Road.StationDelta(LastStation, Station);
		LastStation = Station;
		Time += Dt;
	}
	TestTrue(TEXT("one lap within 60 s"), Progress >= Road.Length());
	TestTrue(FString::Printf(TEXT("stays within 5 cm of the lane centre (max %.4f m)"), MaxLaneError), MaxLaneError < 0.05);
	AddInfo(FString::Printf(TEXT("lap %.2f s at %.2f m/s cruise, max lane-centre error %.4f m"), Time, Config.Autopilot.CruiseSpeed, MaxLaneError));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarTrackBuilderTest, "MiniCarTwin.Track.BuilderCreatesArena", TestFlags)

bool FMiniCarTrackBuilderTest::RunTest(const FString& Parameters)
{
	UWorld* World = UWorld::CreateWorld(EWorldType::Game, false, TEXT("MiniCarTrackBuilderTest"));
	FWorldContext& Context = GEngine->CreateNewWorldContext(EWorldType::Game);
	Context.SetCurrentWorld(World);
	World->InitializeActorsForPlay(FURL());

	ATrackBuilder* Builder = World->SpawnActor<ATrackBuilder>();
	if (TestNotNull(TEXT("builder spawned"), Builder) && TestTrue(TEXT("built on spawn in a game world"), Builder->IsBuilt()))
	{
		TestEqual(TEXT("layout"), Builder->GetTrack().Id, FString(TEXT("ring")));
		// built parts hang off the root; the editor-only camera proxy mesh hangs off the overview camera
		auto CountParts = [Builder]()
		{
			TArray<UStaticMeshComponent*> Meshes;
			Builder->GetComponents(Meshes);
			return Meshes.FilterByPredicate([Builder](const UStaticMeshComponent* Mesh) { return Mesh->GetAttachParent() == Builder->GetRootComponent(); }).Num();
		};
		// floor + 4 walls + 2 traffic lights x 4 parts + 2 signs x 2 parts
		TestEqual(TEXT("static mesh parts"), CountParts(), 1 + 4 + 2 * 4 + 2 * 2);
		TArray<UProceduralMeshComponent*> Mats;
		Builder->GetComponents(Mats);
		TestEqual(TEXT("one mat"), Mats.Num(), 1);
		TestTrue(TEXT("spawn transform in Unreal units"), Builder->GetSpawnTransform().GetLocation().Equals(FVector(-160.0, 220.0, 0.0), 1e-6));
		AddInfo(TEXT("status: ") + Builder->GetStatus());

		Builder->Rebuild();
		TestEqual(TEXT("rebuild replaces parts instead of adding"), CountParts(), 1 + 4 + 2 * 4 + 2 * 2);
	}

	GEngine->DestroyWorldContext(World);
	World->DestroyWorld(false);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarRefereeTest, "MiniCarTwin.Referee.RulesAndViolations", TestFlags)

bool FMiniCarRefereeTest::RunTest(const FString& Parameters)
{
	FTrackDefinition Track;
	if (!LoadRing(*this, Track))
	{
		return false;
	}
	const FTrackRoad& Road = *Track.FindRoad(TEXT("main"));
	const FMiniCarBody Body;
	TArray<FTrackPose2D> NoHazards;

	// 1. Red light violation when crossing s=2.20 moving forward in right lane
	{
		FMiniCarReferee Ref;
		FTrackPose2D P = Road.PoseAt(2.10).Offset(-0.20);
		FTwinVehicleState S{P.X, P.Y, P.Heading, 0.6, 0.0};
		Ref.Reset(Track, S);
		P = Road.PoseAt(2.35).Offset(-0.20);
		S.X = P.X; S.Y = P.Y; S.Yaw = P.Heading; S.Speed = 0.6;
		Ref.Step(Track, S, Body, TEXT("red"), NoHazards, 0.05);
		TestTrue(TEXT("red light flagged"), Ref.bRedLightViolation);
	}

	// 2. Stop sign (s=11.00): violation without dwell, cleared with >= 0.30s dwell
	{
		FMiniCarReferee Ref;
		FTrackPose2D P = Road.PoseAt(10.80).Offset(-0.20);
		FTwinVehicleState S{P.X, P.Y, P.Heading, 0.6, 0.0};
		Ref.Reset(Track, S);
		P = Road.PoseAt(11.30).Offset(-0.20);
		S.X = P.X; S.Y = P.Y; S.Yaw = P.Heading; S.Speed = 0.6;
		Ref.Step(Track, S, Body, TEXT("green"), NoHazards, 0.05);
		TestTrue(TEXT("rolling stop flagged"), Ref.bStopSignViolation);

		P = Road.PoseAt(10.95).Offset(-0.20);
		S.X = P.X; S.Y = P.Y; S.Yaw = P.Heading; S.Speed = 0.0;
		Ref.Reset(Track, S);
		for (int32 i = 0; i < 8; ++i)
		{
			Ref.Step(Track, S, Body, TEXT("green"), NoHazards, 0.05);
		}
		P = Road.PoseAt(11.30).Offset(-0.20);
		S.X = P.X; S.Y = P.Y; S.Yaw = P.Heading; S.Speed = 0.5;
		Ref.Step(Track, S, Body, TEXT("green"), NoHazards, 0.05);
		TestFalse(TEXT("full stop clears stop sign"), Ref.bStopSignViolation);
	}

	// 3. Off-track and hazard collision
	{
		FMiniCarReferee Ref;
		FTrackPose2D P = Road.PoseAt(0.40).Offset(-0.20);
		FTwinVehicleState S{P.X, P.Y, P.Heading, 0.0, 0.0};
		Ref.Reset(Track, S);
		TArray<FTrackPose2D> Hazards = { Road.PoseAt(0.55).Offset(-0.20) };
		Ref.Step(Track, S, Body, TEXT("green"), Hazards, 0.05);
		TestTrue(TEXT("hazard collision detected"), Ref.bCollision);

		S.X = 0.0; S.Y = 0.0; // infield far off-track
		Ref.Step(Track, S, Body, TEXT("green"), NoHazards, 0.05);
		TestTrue(TEXT("off-track detected"), Ref.bOffTrack);
		TestTrue(TEXT("finished after violation"), Ref.bFinished);
	}

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarScan2DTest, "MiniCarTwin.Sensors.Scan2DWallsAndHazard", TestFlags)

bool FMiniCarScan2DTest::RunTest(const FString& Parameters)
{
	FMiniCarVehicleConfig Cfg;
	FString Err;
	if (!FMiniCarVehicleConfig::LoadFromFile(TwinPaths::ResolveProjectPath(VehicleConfig), Cfg, Err))
	{
		AddError(Err);
		return false;
	}
	TestTrue(TEXT("vehicle config has lidar"), Cfg.bHasLidar);

	TArray<FTwinScanObstacle> Obs;
	// Box 1.50 m ahead of lidar mount (lidar at x=0.28 -> box center at x=1.78+0.05=1.83, half=0.05)
	Obs.Add(FTwinScanObstacle::MakeBox(FVector2D(1.83, 0.0), FVector2D(0.05, 0.05), 0.0, 100));

	FTwinLaserScan ScanA, ScanB;
	TwinScan2D::Scan(Cfg.Lidar, FVector2D(0.0, 0.0), 0.0, Obs, Cfg.Lidar.RangeMax, 0, ScanA);
	TwinScan2D::Scan(Cfg.Lidar, FVector2D(0.0, 0.0), 0.0, Obs, Cfg.Lidar.RangeMax, 0, ScanB);

	TestEqual(TEXT("beam count"), ScanA.Ranges.Num(), Cfg.Lidar.NumBeams());
	const int32 CenterBeam = ScanA.Ranges.Num() / 2;
	TestTrue(TEXT("center beam hits hazard"), FMath::IsFinite(ScanA.Ranges[CenterBeam]));
	TestEqual(TEXT("center beam range within 1 cm"), static_cast<double>(ScanA.Ranges[CenterBeam]), 1.50, 0.01);
	TestEqual(TEXT("deterministic center beam"), ScanA.Ranges[CenterBeam], ScanB.Ranges[CenterBeam]);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMiniCarDynamicTrafficAndRefereeTest, "MiniCarTwin.Traffic.DynamicActorsAndRefereeVV", TestFlags)

bool FMiniCarDynamicTrafficAndRefereeTest::RunTest(const FString& Parameters)
{
	FTrackDefinition Track;
	if (!LoadRing(*this, Track))
	{
		return false;
	}
	const FTrackRoad& Road = Track.Roads[0];

	const FString ScenarioJson = TEXT(
		"{\"target_distance_m\":10.0,\"npcs\":["
		"{\"id\":\"lead\",\"kind\":\"lead_vehicle\",\"s\":2.0,\"lateral\":-0.20,\"speed\":0.40,\"target_speed\":0.0,\"trigger_dist\":2.5,\"brake_decel\":2.0},"
		"{\"id\":\"ped\",\"kind\":\"pedestrian\",\"s\":4.0,\"lateral_start\":-0.55,\"lateral_end\":0.45,\"cross_speed\":0.50,\"trigger_dist\":3.0},"
		"{\"id\":\"cutin\",\"kind\":\"cut_in_vehicle\",\"s\":5.2,\"lateral_start\":0.20,\"lateral_end\":-0.20,\"speed\":0.40,\"merge_duration\":1.0,\"trigger_dist\":4.0}"
		"]}"
	);

	FDynamicTrafficManager Traffic;
	Traffic.Reset(Track, ScenarioJson);
	TestEqual(TEXT("3 npcs loaded"), Traffic.GetActors().Num(), 3);

	FMiniCarBody Body;
	FTwinVehicleState Ego{0.0, 0.0, 0.0, 0.60, 0.0};
	const FTrackPose2D EgoStart = Road.PoseAt(0.50).Offset(-0.20);
	Ego.X = EgoStart.X; Ego.Y = EgoStart.Y; Ego.Yaw = EgoStart.Heading;

	FMiniCarReferee Ref;
	Ref.Reset(Track, Ego, 10.0);

	TArray<FTrackPose2D> EmptyHazards;
	TArray<FTrackPose2D> NpcPoses;
	TArray<FVector2D> NpcSizes;
	TArray<double> NpcSpeeds;

	// Step ego near s=2.6m (triggers all 3 NPCs within trigger_dist)
	for (int32 i = 0; i < 30; ++i)
	{
		const double S = 0.50 + i * 0.07;
		const FTrackPose2D P = Road.PoseAt(S).Offset(-0.20);
		Ego.X = P.X; Ego.Y = P.Y; Ego.Yaw = P.Heading;
		Ego.Speed = (i < 15) ? 0.60 : FMath::Max(0.0, 0.60 - (i - 15) * 0.04);
		Traffic.Step(Track, Ego, Ref.SimTime, 0.05);
		Traffic.GetColliderData(NpcPoses, NpcSizes, NpcSpeeds);
		Ref.StepWithTraffic(Track, Ego, Body, TEXT("green"), EmptyHazards, NpcPoses, NpcSizes, NpcSpeeds, 0.05);
	}

	const TArray<FDynamicNpcActor>& Actors = Traffic.GetActors();
	TestTrue(TEXT("lead vehicle triggered & slowed"), Actors[0].bTriggered && Actors[0].SpeedMps < 0.40);
	TestTrue(TEXT("pedestrian triggered & moved laterally"), Actors[1].bTriggered && Actors[1].LateralM > -0.50);
	TestTrue(TEXT("cutin triggered & merged toward right lane"), Actors[2].bTriggered && Actors[2].LateralM < 0.20);
	TestTrue(TEXT("driving score bounded (0,1]"), Ref.DrivingScore > 0.0 && Ref.DrivingScore <= 1.0);
	TestTrue(TEXT("min clearance finite"), Ref.MinClearanceM < 90.0);
	TestTrue(TEXT("comfort jerk recorded"), Ref.MaxAbsJerk > 0.0);

	const FString Metrics = Ref.BuildMetricsJson(Ego, Actors, 0.0, 42, 30);
	TestTrue(TEXT("metrics json contains driving_score"), Metrics.Contains(TEXT("driving_score")));
	TestTrue(TEXT("metrics json contains min_ttc_s"), Metrics.Contains(TEXT("min_ttc_s")));
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
