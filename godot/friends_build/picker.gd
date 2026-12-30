extends Control
## Town menu for the stand-alone walker apps (the folder for friends). Opened without arguments, it lists the towns of
## this app (towns/index.json, "viewer" == this app's urbanmorph/viewer_id) and starts the chosen one by relaunching
## this executable with the viewer's usual arguments. Opened with --glb, it hands over to the viewer (main.tscn).

const SETTINGS := "user://walker.cfg"
const LIGHT_NAMES := {"snownight": "Snow night", "snowdusk": "Snow dusk"}
var root := ""
var box: VBoxContainer
var status: Label


func _ready() -> void:
	if OS.get_cmdline_user_args().has("--glb"):
		get_tree().change_scene_to_file.call_deferred("res://main.tscn")
		return
	DisplayServer.window_set_title(ProjectSettings.get_setting("application/config/name"))
	build_ui()
	root = find_root()
	if root == "":
		var cfg := ConfigFile.new()
		if cfg.load(SETTINGS) == OK and FileAccess.file_exists(String(cfg.get_value("walker", "root", "")).path_join("towns/index.json")):
			root = cfg.get_value("walker", "root")
	fill()
	if OS.get_environment("URBANMORPH_MENU_SHOT") != "":      # test hook: save a picture of the menu, then quit
		await get_tree().create_timer(1.5).timeout
		get_viewport().get_texture().get_image().save_png(OS.get_environment("URBANMORPH_MENU_SHOT"))
		get_tree().quit()
	var auto := OS.get_environment("URBANMORPH_MENU_START")        # test hook: "<town id>:<light>", as a click would
	if auto != "" and root != "":
		var idx = JSON.parse_string(FileAccess.get_file_as_string(root.path_join("towns/index.json")))
		for t in idx["towns"]:
			if t["id"] == auto.get_slice(":", 0):
				start(t, auto.get_slice(":", 1))


## The folder that holds towns/index.json: walk up from the executable (Mac: .../X.app/Contents/MacOS/X).
func find_root() -> String:
	var d := OS.get_executable_path().get_base_dir()
	for i in 7:
		if FileAccess.file_exists(d.path_join("towns/index.json")):
			return d
		var up := d.get_base_dir()
		if up == d:
			break
		d = up
	return ""


func build_ui() -> void:
	var bg := ColorRect.new()
	bg.color = Color(0.11, 0.12, 0.14)
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(bg)
	var scroll := ScrollContainer.new()
	scroll.set_anchors_preset(Control.PRESET_FULL_RECT)
	scroll.offset_left = 40
	scroll.offset_top = 30
	scroll.offset_right = -40
	scroll.offset_bottom = -20
	add_child(scroll)
	box = VBoxContainer.new()
	box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	box.add_theme_constant_override("separation", 14)
	scroll.add_child(box)


func label(t: String, size: int, col := Color(0.92, 0.92, 0.92)) -> Label:
	var l := Label.new()
	l.text = t
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", col)
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	box.add_child(l)
	return l


func fill() -> void:
	for c in box.get_children():
		c.queue_free()
	label(ProjectSettings.get_setting("application/config/name"), 30)
	label("Pick a town and a time of day. Controls: mouse = look, W A S D = walk, Shift = run, Space = jump, " +
		"F = walk / fly, mouse wheel = speed, Esc = free the mouse, Q = quit (back to this menu: open the app again).",
		16, Color(0.75, 0.78, 0.82))
	if root == "":
		label("I can't find the 'towns' folder. Keep this app inside the 'UrbanMorph towns' folder, or choose that " +
			"folder here (on a Mac this also happens when the app was opened before the quarantine step in the READ ME).",
			18, Color(1.0, 0.75, 0.45))
		var b := Button.new()
		b.text = "Choose the 'UrbanMorph towns' folder..."
		b.pressed.connect(choose_root)
		box.add_child(b)
		return
	var idx = JSON.parse_string(FileAccess.get_file_as_string(root.path_join("towns/index.json")))
	var me := String(ProjectSettings.get_setting("urbanmorph/viewer_id", ""))
	var n := 0
	for t in idx["towns"]:
		if t["viewer"] != me:
			continue
		n += 1
		var dir := root.path_join("towns").path_join(t["dir"])
		var have := true
		for g in t["glb"]:
			have = have and FileAccess.file_exists(dir.path_join(String(g).get_basename() + t["cache_ext"]))
		label(t["name"] + ("" if have else "   (not downloaded)"), 22, Color(1, 1, 1) if have else Color(0.5, 0.5, 0.5))
		label(t["about"], 15, Color(0.7, 0.72, 0.76))
		var row := HBoxContainer.new()
		row.add_theme_constant_override("separation", 8)
		box.add_child(row)
		for light in t["lights"]:
			var b := Button.new()
			b.text = "  " + String(LIGHT_NAMES.get(light, String(light).capitalize())) + "  "
			b.disabled = not have
			b.pressed.connect(start.bind(t, String(light)))
			row.add_child(b)
	if n == 0:
		label("No town for this app in towns/index.json.", 18, Color(1.0, 0.75, 0.45))
	status = label("", 16, Color(0.6, 0.85, 0.6))


func start(t: Dictionary, light: String) -> void:
	var dir := root.path_join("towns").path_join(t["dir"])
	var glbs: Array[String] = []
	for g in t["glb"]:
		glbs.append(dir.path_join(g))
	var a: Array[String] = ["--", "--glb", ",".join(glbs), "--viewer", dir.path_join("viewer.json"), "--light", light]
	for e in t["extra"]:
		a.append(String(e))
	for e in OS.get_environment("URBANMORPH_TEST_ARGS").split(" ", false):      # test hook (empty for friends)
		a.append(e)
	status.text = "Opening %s... a big town takes up to a minute." % t["name"]
	if OS.create_process(OS.get_executable_path(), a) > 0:
		await get_tree().create_timer(1.5).timeout
		get_tree().quit()
	else:
		status.text = "Could not start the town."


func choose_root() -> void:
	var fd := FileDialog.new()
	fd.file_mode = FileDialog.FILE_MODE_OPEN_DIR
	fd.access = FileDialog.ACCESS_FILESYSTEM
	fd.use_native_dialog = true
	fd.dir_selected.connect(func(p: String) -> void:
		if FileAccess.file_exists(p.path_join("towns/index.json")):
			root = p
			var cfg := ConfigFile.new()
			cfg.set_value("walker", "root", p)
			cfg.save(SETTINGS)
		fill())
	add_child(fd)
	fd.popup_centered(Vector2i(800, 500))
