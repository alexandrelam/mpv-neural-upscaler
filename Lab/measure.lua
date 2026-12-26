-- SPDX-License-Identifier: MIT
local utils = require 'mp.utils'
local started, last, timer
local tag=os.getenv("SR_TAG")
local shot=os.getenv("SR_CAPTURE")
local stats={}
local function update()
    local t=mp.get_property_number('time-pos')
    if not t then return end
    local passes=mp.get_property_native("vo-passes") or {}
    local total,n,active=0,0,false
    for _,p in ipairs(passes.fresh or {}) do
        total=total+p.avg/1e6
        n=n+1
        if p.desc:find('aggregation') or p.desc:find('Movie 2x') then active=true end
    end
    local s={elapsed=mp.get_time()-started,pts=t,passes=n,active=active,avg_gpu_ms=total}
    for _,name in ipairs({'frame-drop-count','decoder-frame-drop-count','mistimed-frame-count','avsync','vo-res','hwdec-current','osd-width','osd-height','estimated-frame-number','container-fps'}) do
        s[name]=mp.get_property_native(name)
    end
    stats[#stats+1]=s
    local shader=(mp.get_property_native('glsl-shaders') or {})[1]
    if shader then s.shader=shader:match('[^/\\]+$') end
    if n>0 then
        last={}
        for _,p in ipairs(passes.fresh) do
            last[#last+1]={desc=p.desc,avg_ms=p.avg/1e6,peak_ms=p.peak/1e6}
        end
    end
end
mp.register_event("playback-restart",function()
    if started then return end
    started=mp.get_time()
    timer=mp.add_periodic_timer(0.25,update)
    if tag:match('controls$') then
        local function key(t,k) mp.add_timeout(t,function() mp.commandv('keypress',k) end) end
        key(.6,'Ctrl+u')
        key(1.6,'Ctrl+u')
        key(2.6,'Ctrl+d')
        key(3.2,'Ctrl+i')
        key(3.8,'Ctrl+d')
    end
    if shot then
        mp.add_timeout(0.55,function()
            update()
            mp.commandv('screenshot-to-file',shot,'window')
            mp.commandv('quit')
        end)
    end
end)
mp.add_hook('on_unload',50,function()
    if started then update() end
end)
mp.register_event("end-file",function()
    if timer then timer:kill() end
    local f=assert(io.open(tag..'.json','w'))
    f:write(utils.format_json({stats=stats,passes=last}))
    f:close()
end)
