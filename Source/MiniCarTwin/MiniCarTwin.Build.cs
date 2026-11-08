using UnrealBuildTool;

public class MiniCarTwin : ModuleRules
{
	public MiniCarTwin(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",
			"InputCore",
			"TwinCommon",
			"TwinSensors",
			"TwinVehicle"
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"ImageCore",
			"Json",
			"ProceduralMeshComponent",
			"RenderCore",
			"TwinBridge",
			"TwinScenario"
		});
	}
}
