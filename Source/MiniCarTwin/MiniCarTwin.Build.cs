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
			"InputCore"
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"TwinSensors",
			"TwinBridge",
			"TwinVehicle",
			"TwinScenario"
		});
	}
}
