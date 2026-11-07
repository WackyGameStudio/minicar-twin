using UnrealBuildTool;

public class MiniCarTwinEditorTarget : TargetRules
{
	public MiniCarTwinEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("MiniCarTwin");
	}
}
