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
        if p.desc:find('aggregation') or p.desc:find('Movie 2x') or p.desc:find('Restore 1x native output') or p.desc:find('Recurrent 1x native output') then active=true end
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
    if tag:match('recurrent%-keys$') then
        local keys={'Ctrl+g','Ctrl+u','Ctrl+u','Ctrl+i','Ctrl+g','Ctrl+r','Ctrl+g','Ctrl+t','Ctrl+g','Ctrl+d','Ctrl+g','Ctrl+m'}
        for i,k in ipairs(keys) do
            mp.add_timeout(i,function() mp.commandv('keypress',k) end)
        end
    elseif tag:match('restore%-keys$') then
        local keys={'Ctrl+r','Ctrl+u','Ctrl+u','Ctrl+i','Ctrl+r','Ctrl+t','Ctrl+r','Ctrl+t','Ctrl+r','Ctrl+d','Ctrl+r','Ctrl+m'}
        for i,k in ipairs(keys) do
            mp.add_timeout(i,function() mp.commandv('keypress',k) end)
        end
    elseif tag:match('temporal%-keys$') then
        local keys={'Ctrl+t','Ctrl+u','Ctrl+u','Ctrl+t','Ctrl+d','Ctrl+t','Ctrl+i','Ctrl+t','Ctrl+d'}
        for i,k in ipairs(keys) do
            mp.add_timeout(i,function() mp.commandv('keypress',k) end)
        end
    elseif tag:match('modern%-keys$') then
        local keys={'Ctrl+u','Ctrl+u','Ctrl+d','Ctrl+d','Ctrl+d','Ctrl+m','Ctrl+d','Ctrl+m','Ctrl+i'}
        for i,k in ipairs(keys) do
            mp.add_timeout(i,function() mp.commandv('keypress',k) end)
        end
    elseif tag:match('controls$') then
        local function key(t,k) mp.add_timeout(t,function() mp.commandv('keypress',k) end) end
        key(.6,'Ctrl+u')
        key(1.6,'Ctrl+u')
        key(2.6,'Ctrl+d')
        key(3.2,'Ctrl+i')
        key(3.8,'Ctrl+d')
    end
    if shot then
        local frames=tonumber(os.getenv('SR_FRAMES')) or 1
        local targets=os.getenv('SR_TARGETS')
        if targets then
            local positions=utils.parse_json(targets)
            local i=0
            local advance=tonumber(os.getenv('SR_PREROLL') or '0')
            local advancing=false
            local function nextframe()
                i=i+1
                if i>#positions then mp.commandv('quit') return end
                advancing=false
                mp.commandv('seek',tostring(positions[i]-advance/mp.get_property_number('container-fps',24)),'absolute+exact')
            end
            mp.register_event('playback-restart',function()
                if i==0 or advancing then return end
                advancing=true
                local function step()
                    if mp.get_property_number('time-pos',0)<positions[i]-.004 then
                        mp.commandv('frame-step')
                        mp.add_timeout(.085,step)
                        return
                    end
                    update()
                    stats[#stats].capture=i
                    local dest=shot:gsub('%.png$', '-'..(i-1)..'.png')
                    mp.commandv('screenshot-to-file',dest,'window')
                    nextframe()
                end
                mp.add_timeout(.08,step)
            end)
            mp.add_timeout(.15,nextframe)
            return
        end
        local index=0
        local function capture()
            update()
            stats[#stats].capture=index+1
            local path=frames==1 and shot or shot:gsub('%.png$', '-'..index..'.png')
            mp.commandv('screenshot-to-file',path,'window')
            index=index+1
            if index>=frames then mp.commandv('quit') return end
            if (tag:match('temporal%-seek$') or tag:match('recurrent%-seek$')) and index<=2 then
                mp.commandv('seek',tostring((index==1 and 3 or 1)/24),'absolute+exact')
                mp.add_timeout(0.65,capture)
                return
            end
            mp.commandv('frame-step')
            mp.add_timeout(tag:match('^.-recseq%-') and .10 or 0.25,capture)
        end
        mp.add_timeout(0.55,capture)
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
