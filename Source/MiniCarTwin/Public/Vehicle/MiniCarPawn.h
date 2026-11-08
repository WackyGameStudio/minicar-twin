#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Pawn.h"
#include "Track/TrackDefinition.h"
#include "Vehicle/MiniCarVehicleConfig.h"
#include "MiniCarPawn.generated.h"

class ATrackBuilder;
class APlayerController;
class UCameraComponent;
class UMaterialInterface;
class USpringArmComponent;
class UStaticMeshComponent;
class UTwinVehicleMovementComponent;

UENUM(BlueprintType)
enum class EMiniCarControl : uint8
{
	/** Keyboard / gamepad. */
	Manual,
	/** Ground-truth lane follower (oracle). */
	Autopilot,
	/** Commands come from outside (TwinBridge / tests). */
	External
};

UENUM(BlueprintType)
enum class EMiniCarView : uint8
{
	Chase,
	/** The calibrated front camera (sensor framing). */
	Front,
	/** Track overview from above. */
	Top
};

/**
 * Mini car driven by the kinematic bicycle model (TwinVehicle) inside the track frame.
 *
 * The vehicle config (vehicles/minicar.json) sets body size, dynamics, camera intrinsics and mount.
 * Proxy body until the real model is in.
 *
 * Keys: W/S or arrows drive, A/D steer, C cycles views, P toggles autopilot, R resets to the spawn pose.
 * Command line: -MiniCarAutopilot, -MiniCarView=chase|front|top, -MiniCarVehicle=<path>
 */
UCLASS()
class MINICARTWIN_API AMiniCarPawn : public APawn
{
	GENERATED_BODY()

public:
	AMiniCarPawn();

	virtual void Tick(float DeltaSeconds) override;

	UPROPERTY(EditAnywhere, Category = "MiniCar")
	FString VehicleFile = TEXT("vehicles/minicar.json");

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "MiniCar")
	EMiniCarControl Control = EMiniCarControl::Manual;

	UFUNCTION(BlueprintCallable, Category = "MiniCar")
	void SetView(EMiniCarView NewView);

	UFUNCTION(BlueprintPure, Category = "MiniCar")
	EMiniCarView GetView() const { return View; }

	UFUNCTION(BlueprintCallable, Category = "MiniCar")
	void ResetToSpawn();

	const FMiniCarVehicleConfig& GetConfig() const { return Config; }
	UTwinVehicleMovementComponent* GetMovement() const { return Movement; }
	ATrackBuilder* GetTrack() const { return Track.Get(); }

	/** Projection of base_link onto the first road of the track. */
	bool GetRoadProjection(FTrackProjection& OutProjection) const;

	/** Distance driven along the road reference line since spawn (m, negative when reversing). */
	double GetProgress() const { return Progress; }

protected:
	virtual void BeginPlay() override;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<USceneComponent> BaseLink;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UStaticMeshComponent> Body;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UStaticMeshComponent> CameraMast;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UStaticMeshComponent> WheelFrontLeft;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UStaticMeshComponent> WheelFrontRight;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UStaticMeshComponent> WheelRearLeft;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UStaticMeshComponent> WheelRearRight;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UTwinVehicleMovementComponent> Movement;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UCameraComponent> FrontCamera;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<USpringArmComponent> ChaseArm;

	UPROPERTY(VisibleAnywhere, Category = "MiniCar")
	TObjectPtr<UCameraComponent> ChaseCamera;

private:
	void LoadConfig();
	void ApplyConfig();
	void HandleKeys(APlayerController* PlayerController);
	FTwinVehicleCommand ReadManualCommand(const APlayerController* PlayerController) const;
	void UpdateWheels();
	void UpdateProgress();
	void Paint(UStaticMeshComponent* Component, const FLinearColor& Color);

	FMiniCarVehicleConfig Config;
	TWeakObjectPtr<ATrackBuilder> Track;
	EMiniCarView View = EMiniCarView::Chase;
	double Progress = 0.0;
	double LastStation = 0.0;
	bool bHasStation = false;
	double FrontWheelX = 0.26;

	UPROPERTY(Transient)
	TObjectPtr<UMaterialInterface> ProxyMaterial;
};
