#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Track/DynamicTraffic.h"
#include "Track/TrackDefinition.h"
#include "TwinScan2D.h"
#include "TrackBuilder.generated.h"

class UCameraComponent;
class UMaterialInstanceDynamic;
class UMaterialInterface;
class UStaticMesh;
class UStaticMeshComponent;
class UTexture2D;

/**
 * Builds the arena from a track layout file: the printed mat (texture baked by the Python track tools), the
 * floor, low walls along the mat edges and proxy props.
 *
 * The actor transform is the track frame: origin at the mat centre on the floor, track +x along the actor's
 * forward axis, track +y along the actor's left (-Y). Keep the actor unscaled.
 *
 * Game worlds build in PostInitializeComponents, before the player pawn is spawned. In the editor use the
 * Rebuild button. Built components are transient and never saved with the level.
 *
 * Command line: -TrackLayout=<id or path> -TrackStyle=<style id>
 */
UCLASS()
class MINICARTWIN_API ATrackBuilder : public AActor
{
	GENERATED_BODY()

public:
	ATrackBuilder();

	/** Layout file, relative to the project directory. */
	UPROPERTY(EditAnywhere, Category = "Track")
	FString LayoutFile = TEXT("tracks/layouts/ring.json");

	/** Mat print style; the textures are read from <BakedTracksDir>/<layout id>/<style>/. */
	UPROPERTY(EditAnywhere, Category = "Track")
	FString StyleId = TEXT("default");

	UPROPERTY(EditAnywhere, Category = "Track")
	FString BakedTracksDir = TEXT("data/tracks");

	/** Opaque lit material with a "BaseTexture" texture parameter. */
	UPROPERTY(EditAnywhere, Category = "Track|Look")
	TSoftObjectPtr<UMaterialInterface> MatMaterial;

	/** Material with a "Color" vector parameter for floor, walls and proxy props. */
	UPROPERTY(EditAnywhere, Category = "Track|Look")
	TSoftObjectPtr<UMaterialInterface> ProxyMaterial;

	UPROPERTY(EditAnywhere, Category = "Track|Look")
	FLinearColor FloorColor = FLinearColor(0.30f, 0.30f, 0.29f);

	UPROPERTY(EditAnywhere, Category = "Track|Look")
	FLinearColor WallColor = FLinearColor(0.72f, 0.72f, 0.70f);

	/** Side of the square floor around the arena (m). */
	UPROPERTY(EditAnywhere, Category = "Track|Look", meta = (ClampMin = "1"))
	double FloorSize = 40.0;

	/** Parse the layout and (re)create the mat, floor, walls and props. */
	UFUNCTION(CallInEditor, Category = "Track")
	void Rebuild();

	/** Parse the layout if it is not loaded yet (no components are created). Safe before BeginPlay. */
	bool EnsureLoaded();

	bool IsLoaded() const { return bLoaded; }
	bool IsBuilt() const { return bBuilt; }
	const FTrackDefinition& GetTrack() const { return Track; }
	/** Human-readable build result, including warnings such as a missing or stale bake. */
	const FString& GetStatus() const { return Status; }
	const FString& GetStyle() const { return ActiveStyleId; }

	/** Track frame (metres, ROS axes) to world. */
	FTransform GetTrackToWorld() const { return GetActorTransform(); }
	FTransform TrackPoseToWorld(const FTrackPose2D& Pose, double Z = 0.0) const;

	bool GetSpawnPose(FTrackPose2D& OutPose) const;
	FTransform GetSpawnTransform() const;

	/** True when a rectangular footprint (metres from the reference point) stays inside the walls. */
	bool IsInsideArena(const FTrackPose2D& Pose, double Front, double Rear, double HalfWidth) const;

	UCameraComponent* GetOverviewCamera() const { return OverviewCamera; }

	/** Switch active layout and style if different from the currently loaded ones. */
	void ApplyLayoutAndStyle(const FString& NewLayoutIdOrPath, const FString& NewStyleId);

	/** Set all traffic lights to "red" or "green" (updates lamp emissive & color). */
	void SetTrafficLightState(const FString& NewState);
	const FString& GetTrafficLightState() const { return ActiveTrafficLightState; }

	/** Control hazard obstacles: when bUseOverride is true, controls visibility and optional placement along road[0]. */
	void SetHazardState(bool bUseOverride, bool bEnabled, double StationM, double LateralM = -0.20);
	void GetActiveHazardPoses(TArray<FTrackPose2D>& OutPoses) const;

	/** Apply domain randomization lighting and manual exposure to world DirectionalLight & PostProcessVolume. */
	void ApplyDomainRandomization(double SunPitchDeg, double SunYawDeg, double ExposureEv);

	/** Populate static 2D LiDAR obstacles (4 perimeter walls, props, and active hazards). */
	void GetStaticScanObstacles(TArray<FTwinScanObstacle>& OutObstacles) const;

	/** Sync pooled transient meshes for dynamic traffic actors (vehicles & pedestrians). */
	void SyncDynamicNpcMeshes(const TArray<FDynamicNpcActor>& Npcs);

protected:
	virtual void PostInitializeComponents() override;

	UPROPERTY(VisibleAnywhere, Category = "Track")
	TObjectPtr<USceneComponent> TrackRoot;

	/** Top-down view of the whole arena (used as a spectator view). */
	UPROPERTY(VisibleAnywhere, Category = "Track")
	TObjectPtr<UCameraComponent> OverviewCamera;

private:
	void ApplyCommandLine();
	void ClearBuilt();
	void BuildMat();
	void BuildFloorAndWalls();
	void BuildProps();
	void PlaceOverviewCamera();
	void CheckBake(const FString& BakeDir);
	void AddWarning(const FString& Message);

	UStaticMeshComponent* AddMesh(UStaticMesh* Mesh, const FTransform& Relative, const FLinearColor& Color, const FName& Name);
	UMaterialInterface* ResolveProxyMaterial();

	FTrackDefinition Track;
	FString ActiveStyleId;
	FString Status;
	bool bLoaded = false;
	bool bBuilt = false;
	bool bCommandLineApplied = false;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UActorComponent>> BuiltComponents;

	UPROPERTY(Transient)
	TObjectPtr<UTexture2D> MatTexture;

	FString MatTextureKey;

	UPROPERTY(Transient)
	TObjectPtr<UMaterialInterface> CachedProxyMaterial;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UMaterialInstanceDynamic>> LampRedMaterials;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UMaterialInstanceDynamic>> LampGreenMaterials;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UStaticMeshComponent>> StaticHazardComponents;

	UPROPERTY(Transient)
	TObjectPtr<UStaticMeshComponent> DynamicHazardMesh;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UStaticMeshComponent>> DynamicNpcMeshes;

	FString ActiveTrafficLightState = TEXT("green");
	bool bHazardOverride = false;
	bool bHazardOverrideEnabled = false;
	TOptional<FTrackPose2D> DynamicHazardPose;
};
