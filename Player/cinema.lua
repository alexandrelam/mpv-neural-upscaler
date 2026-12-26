-- SPDX-License-Identifier: MIT
-- Private to the launcher. Toggle only the single shader supplied on the command line.
local path=(mp.get_property_native("glsl-shaders") or {})[1]
if not path then mp.msg.error("Missing shader path") return end
local enabled,manual=true,false
local modern={'vivid','crisp','natural'}
local classic={'movie','detail'}
local family,index=modern,1
local dir=path:match('^(.*[/\\])') or ''
local temporal=path==dir..'temporal.glsl'
local recurrent=path==dir..'recurrent.glsl'
local restore=recurrent or path==dir..'restore1x.glsl'
local names={movie='Movie 2x',detail='Movie 2x Detail',natural='Natural',vivid='Vivid',crisp='Crisp'}
for _,modes in ipairs({modern,classic}) do
    for i,name in ipairs(modes) do
        if path==dir..name..'.glsl' then family,index=modes,i end
    end
end
local function label()
    return restore and (recurrent and 'Recurrent 1x' or 'Restore 1x') or temporal and 'Temporal 2x' or names[family[index]]
end
local function apply(on)
    enabled=on
    local shader=restore and (recurrent and 'recurrent' or 'restore1x') or temporal and 'temporal' or family[index]
    mp.set_property_native("glsl-shaders",on and {dir..shader..'.glsl'} or {})
end
local function status()
    local passes=(mp.get_property_native('vo-passes') or {}).fresh or {}
    local active=false
    local ms=0
    for _,p in ipairs(passes) do
        if p.desc:find('aggregation') or p.desc:find('Movie 2x') or p.desc:find('Restore 1x native output') or p.desc:find('Recurrent 1x native output') then active=true end
        ms=ms+p.avg/1e6
    end
    local mode=active and label() or (enabled and (restore and 'Restore inactive' or 'Waiting for upscale') or 'Standard scaling')
    mp.osd_message(string.format("%s   |   %d x %d\nGPU passes %.1f ms avg   |   %d dropped",mode,
        mp.get_property_number('osd-width',0),mp.get_property_number('osd-height',0),ms,
        mp.get_property_number('frame-drop-count',0)),3)
end
local function supported()
    local w=mp.get_property_number('width',0)
    local h=mp.get_property_number('height',0)
    local trc=mp.get_property('video-params/gamma','')
    return w<=1920 and h<=1080 and w%2==0 and h%2==0 and trc~='pq' and trc~='hlg'
end
local function automatic()
    if restore and not supported() then
        if enabled then apply(false) end
        return
    end
    if manual then return end
    local fps=mp.get_property_number('container-fps',0)
    local trc=mp.get_property('video-params/gamma','')
    local w=mp.get_property_number('width',0)
    local h=mp.get_property_number('height',0)
    local use=fps<=30.1 and w<=1920 and h<=1080 and trc~='pq' and trc~='hlg'
    if use~=enabled then apply(use) end
end
mp.register_event('start-file',function() manual=false end)
mp.register_event('file-loaded',automatic)
mp.register_event('video-reconfig',automatic)
mp.add_key_binding('Ctrl+g','toggle-recurrent',function()
    if not supported() then
        mp.osd_message('Recurrent needs even-sized SDR video up to 1920 x 1080',2)
        return
    end
    manual=true
    recurrent=not (restore and recurrent)
    restore=true
    apply(true)
    mp.osd_message(label(),2)
end)
mp.add_key_binding('Ctrl+r','toggle-restore',function()
    if not restore and not supported() then
        mp.osd_message('Restore needs even-sized SDR video up to 1920 x 1080',2)
        return
    end
    manual=true
    restore=not restore
    apply(true)
    mp.osd_message(label(),2)
end)
mp.add_key_binding('Ctrl+t','toggle-temporal',function()
    if (restore or not temporal) and (mp.get_property_number('width',0)>1920 or mp.get_property_number('height',0)>1080) then
        mp.osd_message('Temporal supports up to 1920 x 1080 input',2)
        return
    end
    manual=true
    temporal=restore or not temporal
    restore=false
    apply(true)
    mp.osd_message(label(),2)
end)
mp.add_key_binding('Ctrl+u','toggle-upscale',function()
    if restore and not enabled and not supported() then
        mp.osd_message('Restore needs even-sized SDR video up to 1920 x 1080',2)
        return
    end
    manual=true
    apply(not enabled)
    mp.osd_message(enabled and label()..' enabled' or (restore and 'Restore off' or 'Lanczos'),2)
end)
mp.add_key_binding('Ctrl+d','toggle-detail',function()
    manual=true
    restore=false
    temporal=false
    index=index % #family + 1
    apply(true)
    mp.osd_message(label(),2)
end)
mp.add_key_binding('Ctrl+m','toggle-model',function()
    manual=true
    restore=false
    temporal=false
    family=(family==modern) and classic or modern
    index=1
    apply(true)
    mp.osd_message(label(),2)
end)
mp.add_key_binding('Ctrl+i','check-upscale',status)
