using UnrealBuildTool;

public class MiniCarTwinTarget : TargetRules
{
	public MiniCarTwinTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Game;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("MiniCarTwin");
	}
}
