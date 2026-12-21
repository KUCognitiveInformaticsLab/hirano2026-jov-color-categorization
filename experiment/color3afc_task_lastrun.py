#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2021.2.3),
    on Fri Apr 18 10:51:06 2025
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

from __future__ import absolute_import, division

from psychopy import locale_setup
from psychopy import prefs
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors
from psychopy.constants import (NOT_STARTED, STARTED, PLAYING, PAUSED,
                                STOPPED, FINISHED, PRESSED, RELEASED, FOREVER)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

from psychopy.hardware import keyboard

import psychopy.visual

win = visual.Window()


# Ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
os.chdir(_thisDir)

# Store info about the experiment session
psychopyVersion = '2021.2.3'
expName = '2024_10_Color3AFCタスク'  # from the Builder filename that created this script
expInfo = {'participant': '', 'session': '001'}
dlg = gui.DlgFromDict(dictionary=expInfo, sortKeys=False, title=expName)
if dlg.OK == False:
    core.quit()  # user pressed cancel
expInfo['date'] = data.getDateStr()  # add a simple timestamp
expInfo['expName'] = expName
expInfo['psychopyVersion'] = psychopyVersion

# Data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
filename = _thisDir + os.sep + u'data/%s_%s_%s' % (expInfo['participant'], expName, expInfo['date'])

# An ExperimentHandler isn't essential but helps with data saving
thisExp = data.ExperimentHandler(name=expName, version='',
    extraInfo=expInfo, runtimeInfo=None,
    originPath=-1,
    savePickle=True, saveWideText=True,
    dataFileName=filename)
# save a log file for detail verbose info
logFile = logging.LogFile(filename+'.log', level=logging.EXP)
logging.console.setLevel(logging.WARNING)  # this outputs to the screen, not a file

endExpNow = False  # flag for 'escape' or other condition => quit the exp
frameTolerance = 0.001  # how close to onset before 'same' frame

# Start Code - component code to be run after the window creation

# Setup the Window
win = visual.Window(
    size=[1440, 900], fullscr=True, screen=0, 
    winType='pyglet', allowGUI=False, allowStencil=False,
    monitor='testMonitor', color=[-1,-1,-1], colorSpace='rgb',
    blendMode='avg', useFBO=True, 
    units='height')
# store frame rate of monitor if we can measure it
expInfo['frameRate'] = win.getActualFrameRate()
if expInfo['frameRate'] != None:
    frameDur = 1.0 / round(expInfo['frameRate'])
else:
    frameDur = 1.0 / 60.0  # could not measure, so guess

# Setup eyetracking
ioDevice = ioConfig = ioSession = ioServer = eyetracker = None

# create a default keyboard (e.g. to check for escape)
defaultKeyboard = keyboard.Keyboard()

# Initialize components for Routine "explanation"
explanationClock = core.Clock()
key_resp = keyboard.Keyboard()
explanation1 = visual.TextStim(win=win, name='explanation1',
    text='Please select a color patch that has the most close surface color.',
    font='Open Sans',
    pos=(0, 0.15), height=0.1, wrapWidth=1.3, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=-1.0);
explanation2 = visual.TextStim(win=win, name='explanation2',
    text='If you can start the task, please press the space key.',
    font='Open Sans',
    pos=(0, -0.15), height=0.1, wrapWidth=1.3, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=-2.0);
counter = visual.TextStim(win=win, name='counter',
    text='',
    font='Open Sans',
    pos=(0.4, -0.4), height=0.1, wrapWidth=None, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=-3.0);
# Set experiment start values for variable component n
n = 1
nContainer = []

# Initialize components for Routine "position_guide"
position_guideClock = core.Clock()
guide_L = visual.ShapeStim(
    win=win, name='guide_L', vertices='cross',
    size=(0.05, 0.05),
    ori=0.0, pos=[0,0],
    lineWidth=1.0,     colorSpace='rgb',  lineColor='white', fillColor='white',
    opacity=None, depth=0.0, interpolate=True)
guide_D = visual.ShapeStim(
    win=win, name='guide_D', vertices='cross',
    size=[1.0, 1.0],
    ori=0.0, pos=[0,0],
    lineWidth=1.0,     colorSpace='rgb',  lineColor='white', fillColor='white',
    opacity=None, depth=-1.0, interpolate=True)
key_resp_3 = keyboard.Keyboard()

# Initialize components for Routine "Color_shift_3AFC"
Color_shift_3AFCClock = core.Clock()
image = visual.ImageStim(
    win=win,
    name='image', 
    image='sin', mask=None,
    ori=0.0, pos=(0, 0.1), size=1.0,
    color=[1,1,1], colorSpace='rgb', opacity=None,
    flipHoriz=False, flipVert=False,
    texRes=128.0, interpolate=True, depth=0.0)
key_resp_2 = keyboard.Keyboard()
circle_L = visual.ShapeStim(
    win=win, name='circle_L',
    size=[1.0, 1.0], vertices='circle',
    ori=0.0, pos=[0,0],
    lineWidth=2.0,     colorSpace='rgb',  lineColor='black', fillColor=None,
    opacity=None, depth=-3.0, interpolate=True)
circle_D = visual.ShapeStim(
    win=win, name='circle_D',
    size=[1.0, 1.0], vertices='circle',
    ori=0.0, pos=[0,0],
    lineWidth=2.0,     colorSpace='rgb',  lineColor='black', fillColor=None,
    opacity=None, depth=-4.0, interpolate=True)
circle_D_2 = visual.ShapeStim(
    win=win, name='circle_D_2',
    size=[1.0, 1.0], vertices='circle',
    ori=0.0, pos=[0,0],
    lineWidth=2.0,     colorSpace='rgb',  lineColor='black', fillColor=None,
    opacity=None, depth=-5.0, interpolate=True)
Color1_L = visual.ShapeStim(
    win=win, name='Color1_L',
    size=(0.06, 0.06), vertices='circle',
    ori=0.0, pos=(-0.3, -0.35),
    lineWidth=1.0,     colorSpace='rgb',  lineColor=None, fillColor='white',
    opacity=None, depth=-6.0, interpolate=True)
Color2_L = visual.ShapeStim(
    win=win, name='Color2_L',
    size=[1.0, 1.0], vertices='circle',
    ori=0.0, pos=(0.3, -0.35),
    lineWidth=1.0,     colorSpace='rgb',  lineColor=None, fillColor='white',
    opacity=None, depth=-7.0, interpolate=True)
Color1_D = visual.ShapeStim(
    win=win, name='Color1_D',
    size=(0.06, 0.06), vertices='circle',
    ori=0.0, pos=(-0.3, -0.45),
    lineWidth=1.0,     colorSpace='rgb',  lineColor=None, fillColor='white',
    opacity=None, depth=-8.0, interpolate=True)
Color2_D = visual.ShapeStim(
    win=win, name='Color2_D',
    size=(0.06, 0.06), vertices='circle',
    ori=0.0, pos=(0.3, -0.45),
    lineWidth=1.0,     colorSpace='rgb',  lineColor=None, fillColor='white',
    opacity=None, depth=-9.0, interpolate=True)
Rating_light = visual.Slider(win=win, name='Rating_light',
    startValue=None, size=(0.26, 0.03), pos=(0, -0.35), units=None,
    labels=None, ticks=(-1,0,1), granularity=1.0,
    style='rating', styleTweaks=(), opacity=None,
    color='LightGray', fillColor='White', borderColor=None, colorSpace='rgb',
    font='Open Sans', labelHeight=0.05,
    flip=False, depth=-10, readOnly=False)
Rating_dark = visual.Slider(win=win, name='Rating_dark',
    startValue=None, size=(0.26, 0.03), pos=(0, -0.45), units=None,
    labels=None, ticks=(-1,0,1), granularity=1.0,
    style='rating', styleTweaks=(), opacity=None,
    color='LightGray', fillColor='White', borderColor=None, colorSpace='rgb',
    font='Open Sans', labelHeight=0.05,
    flip=False, depth=-11, readOnly=False)
inner_c_left = visual.ShapeStim(
    win=win, name='inner_c_left',
    size=(0.05, 0.05), vertices='circle',
    ori=0.0, pos=(-0.3, -0.45),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='black', fillColor=None,
    opacity=None, depth=-12.0, interpolate=True)
inner_c_right = visual.ShapeStim(
    win=win, name='inner_c_right',
    size=(0.05, 0.05), vertices='circle',
    ori=0.0, pos=(0.3, -0.45),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='black', fillColor=None,
    opacity=None, depth=-13.0, interpolate=True)
center_1 = visual.ShapeStim(
    win=win, name='center_1',
    size=(0.06, 0.06), vertices='circle',
    ori=0.0, pos=(0, -0.35),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='white', fillColor=None,
    opacity=None, depth=-14.0, interpolate=True)
center_2 = visual.ShapeStim(
    win=win, name='center_2',
    size=(0.06, 0.06), vertices='circle',
    ori=0.0, pos=(0, -0.45),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='white', fillColor=None,
    opacity=None, depth=-15.0, interpolate=True)
center_2_2 = visual.ShapeStim(
    win=win, name='center_2_2',
    size=(0.05, 0.05), vertices='circle',
    ori=0.0, pos=(0, -0.45),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='white', fillColor=None,
    opacity=None, depth=-16.0, interpolate=True)
triangle1_L = visual.ShapeStim(
    win=win, name='triangle1_L',
    size=(0.05, 0.1), vertices='triangle',
    ori=-90.0, pos=(-0.15, -0.35),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='white', fillColor=None,
    opacity=None, depth=-17.0, interpolate=True)
triangle2_L = visual.ShapeStim(
    win=win, name='triangle2_L',
    size=(0.05, 0.1), vertices='triangle',
    ori=90.0, pos=(0.15, -0.35),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='white', fillColor=None,
    opacity=None, depth=-18.0, interpolate=True)
triangle1_D = visual.ShapeStim(
    win=win, name='triangle1_D',
    size=(0.05, 0.1), vertices='triangle',
    ori=-90.0, pos=(-0.15, -0.45),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='white', fillColor=None,
    opacity=None, depth=-19.0, interpolate=True)
triangle2_D = visual.ShapeStim(
    win=win, name='triangle2_D',
    size=(0.05, 0.1), vertices='triangle',
    ori=90.0, pos=(0.15, -0.45),
    lineWidth=2.0,     colorSpace='rgb',  lineColor='white', fillColor=None,
    opacity=None, depth=-20.0, interpolate=True)
key_select_light = keyboard.Keyboard()
key_select_dark = keyboard.Keyboard()

# Create some handy timers
globalClock = core.Clock()  # to track the time since experiment started
routineTimer = core.CountdownTimer()  # to track time remaining of each (non-slip) routine 

# set up handler to look after randomisation of conditions etc
object_hue = data.TrialHandler(nReps=1.0, method='random', 
    extraInfo=expInfo, originPath=-1,
    trialList=data.importConditions('object_position_setting.csv'),
    seed=None, name='object_hue')
thisExp.addLoop(object_hue)  # add the loop to the experiment
thisObject_hue = object_hue.trialList[0]  # so we can initialise stimuli with some values
# abbreviate parameter names if possible (e.g. rgb = thisObject_hue.rgb)
if thisObject_hue != None:
    for paramName in thisObject_hue:
        exec('{} = thisObject_hue[paramName]'.format(paramName))

for thisObject_hue in object_hue:
    currentLoop = object_hue
    # abbreviate parameter names if possible (e.g. rgb = thisObject_hue.rgb)
    if thisObject_hue != None:
        for paramName in thisObject_hue:
            exec('{} = thisObject_hue[paramName]'.format(paramName))
    
    # ------Prepare to start Routine "explanation"-------
    continueRoutine = True
    # update component parameters for each repeat
    key_resp.keys = []
    key_resp.rt = []
    _key_resp_allKeys = []
    counter.setText(str(n) + " / 30")
    n+=1
    win.mouseVisible = False
    # keep track of which components have finished
    explanationComponents = [key_resp, explanation1, explanation2, counter]
    for thisComponent in explanationComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    explanationClock.reset(-_timeToFirstFrame)  # t0 is time of first possible flip
    frameN = -1
    
    # -------Run Routine "explanation"-------
    while continueRoutine:
        # get current time
        t = explanationClock.getTime()
        tThisFlip = win.getFutureFlipTime(clock=explanationClock)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *key_resp* updates
        waitOnFlip = False
        if key_resp.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp.frameNStart = frameN  # exact frame index
            key_resp.tStart = t  # local t and not account for scr refresh
            key_resp.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp, 'tStartRefresh')  # time at next scr refresh
            key_resp.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp.status == STARTED and not waitOnFlip:
            theseKeys = key_resp.getKeys(keyList=['space'], waitRelease=False)
            _key_resp_allKeys.extend(theseKeys)
            if len(_key_resp_allKeys):
                key_resp.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                key_resp.rt = _key_resp_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        
        # *explanation1* updates
        if explanation1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            explanation1.frameNStart = frameN  # exact frame index
            explanation1.tStart = t  # local t and not account for scr refresh
            explanation1.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(explanation1, 'tStartRefresh')  # time at next scr refresh
            explanation1.setAutoDraw(True)
        
        # *explanation2* updates
        if explanation2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            explanation2.frameNStart = frameN  # exact frame index
            explanation2.tStart = t  # local t and not account for scr refresh
            explanation2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(explanation2, 'tStartRefresh')  # time at next scr refresh
            explanation2.setAutoDraw(True)
        
        # *counter* updates
        if counter.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            counter.frameNStart = frameN  # exact frame index
            counter.tStart = t  # local t and not account for scr refresh
            counter.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(counter, 'tStartRefresh')  # time at next scr refresh
            counter.setAutoDraw(True)
        
        # check for quit (typically the Esc key)
        if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
            core.quit()
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in explanationComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # -------Ending Routine "explanation"-------
    for thisComponent in explanationComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # check responses
    if key_resp.keys in ['', [], None]:  # No response was made
        key_resp.keys = None
    object_hue.addData('key_resp.keys',key_resp.keys)
    if key_resp.keys != None:  # we had a response
        object_hue.addData('key_resp.rt', key_resp.rt)
    # the Routine "explanation" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # ------Prepare to start Routine "position_guide"-------
    continueRoutine = True
    # update component parameters for each repeat
    guide_L.setPos((x_L, y_L+0.1))
    guide_D.setPos((x_D, y_D+0.1))
    guide_D.setSize((0.05, 0.05))
    key_resp_3.keys = []
    key_resp_3.rt = []
    _key_resp_3_allKeys = []
    # keep track of which components have finished
    position_guideComponents = [guide_L, guide_D, key_resp_3]
    for thisComponent in position_guideComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    position_guideClock.reset(-_timeToFirstFrame)  # t0 is time of first possible flip
    frameN = -1
    
    # -------Run Routine "position_guide"-------
    while continueRoutine:
        # get current time
        t = position_guideClock.getTime()
        tThisFlip = win.getFutureFlipTime(clock=position_guideClock)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *guide_L* updates
        if guide_L.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            guide_L.frameNStart = frameN  # exact frame index
            guide_L.tStart = t  # local t and not account for scr refresh
            guide_L.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(guide_L, 'tStartRefresh')  # time at next scr refresh
            guide_L.setAutoDraw(True)
        
        # *guide_D* updates
        if guide_D.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            guide_D.frameNStart = frameN  # exact frame index
            guide_D.tStart = t  # local t and not account for scr refresh
            guide_D.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(guide_D, 'tStartRefresh')  # time at next scr refresh
            guide_D.setAutoDraw(True)
        
        # *key_resp_3* updates
        waitOnFlip = False
        if key_resp_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_3.frameNStart = frameN  # exact frame index
            key_resp_3.tStart = t  # local t and not account for scr refresh
            key_resp_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_3, 'tStartRefresh')  # time at next scr refresh
            key_resp_3.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_3.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_3.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_3.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_3.getKeys(keyList=['space'], waitRelease=False)
            _key_resp_3_allKeys.extend(theseKeys)
            if len(_key_resp_3_allKeys):
                key_resp_3.keys = _key_resp_3_allKeys[-1].name  # just the last key pressed
                key_resp_3.rt = _key_resp_3_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
            core.quit()
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in position_guideComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # -------Ending Routine "position_guide"-------
    for thisComponent in position_guideComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # check responses
    if key_resp_3.keys in ['', [], None]:  # No response was made
        key_resp_3.keys = None
    object_hue.addData('key_resp_3.keys',key_resp_3.keys)
    if key_resp_3.keys != None:  # we had a response
        object_hue.addData('key_resp_3.rt', key_resp_3.rt)
    # the Routine "position_guide" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    trials = data.TrialHandler(nReps=3.0, method='random', 
        extraInfo=expInfo, originPath=-1,
        trialList=data.importConditions('alpha.xlsx'),
        seed=None, name='trials')
    thisExp.addLoop(trials)  # add the loop to the experiment
    thisTrial = trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
    if thisTrial != None:
        for paramName in thisTrial:
            exec('{} = thisTrial[paramName]'.format(paramName))
    
    for thisTrial in trials:
        currentLoop = trials
        # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
        if thisTrial != None:
            for paramName in thisTrial:
                exec('{} = thisTrial[paramName]'.format(paramName))
        
        # ------Prepare to start Routine "Color_shift_3AFC"-------
        continueRoutine = True
        # update component parameters for each repeat
        image.setSize((width, height))
        #alpha = level
        path_target = "./stimulus/" + str(obje) + "_hue+" + str(hue) +"/alpha_" + str(alpha) + ".png"
        key_resp_2.keys = []
        key_resp_2.rt = []
        _key_resp_2_allKeys = []
        circle_L.setPos((x_L, y_L+0.1))
        circle_L.setSize((r_L, r_L))
        circle_D.setPos((x_D, y_D+0.1))
        circle_D.setSize((r_D,r_D))
        circle_D_2.setPos((x_D, y_D+0.1))
        circle_D_2.setSize((r_D*0.8, r_D*0.8))
        Color1_L.setFillColor((R1_L, G1_L, B1_L))
        Color2_L.setFillColor((R2_L, G2_L, B2_L))
        Color2_L.setSize((0.06, 0.06))
        Color1_D.setFillColor((R1_D, G1_D, B1_D))
        Color2_D.setFillColor((R2_D, G2_D, B2_D))
        Rating_light.reset()
        Rating_dark.reset()
        key_select_light.keys = []
        key_select_light.rt = []
        _key_select_light_allKeys = []
        key_select_dark.keys = []
        key_select_dark.rt = []
        _key_select_dark_allKeys = []
        # keep track of which components have finished
        Color_shift_3AFCComponents = [image, key_resp_2, circle_L, circle_D, circle_D_2, Color1_L, Color2_L, Color1_D, Color2_D, Rating_light, Rating_dark, inner_c_left, inner_c_right, center_1, center_2, center_2_2, triangle1_L, triangle2_L, triangle1_D, triangle2_D, key_select_light, key_select_dark]
        for thisComponent in Color_shift_3AFCComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        Color_shift_3AFCClock.reset(-_timeToFirstFrame)  # t0 is time of first possible flip
        frameN = -1
        
        # -------Run Routine "Color_shift_3AFC"-------
        while continueRoutine:
            # get current time
            t = Color_shift_3AFCClock.getTime()
            tThisFlip = win.getFutureFlipTime(clock=Color_shift_3AFCClock)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *image* updates
            if image.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                image.frameNStart = frameN  # exact frame index
                image.tStart = t  # local t and not account for scr refresh
                image.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(image, 'tStartRefresh')  # time at next scr refresh
                image.setAutoDraw(True)
            if image.status == STARTED:  # only update if drawing
                image.setImage(path_target, log=False)
            if key_select_light.keys=="q":
                Rating_light.markerPos = -1
            elif key_select_light.keys=="w":
                Rating_light.markerPos = 0
            elif key_select_light.keys=="e":
                Rating_light.markerPos = 1
                
            if key_select_dark.keys=="j":
                Rating_dark.markerPos = -1
            elif key_select_dark.keys=="k":
                Rating_dark.markerPos = 0
            elif key_select_dark.keys=="l":
                Rating_dark.markerPos = 1
            
            # *key_resp_2* updates
            waitOnFlip = False
            if key_resp_2.status == NOT_STARTED and Rating_light.markerPos != None and Rating_dark.markerPos != None:
                # keep track of start time/frame for later
                key_resp_2.frameNStart = frameN  # exact frame index
                key_resp_2.tStart = t  # local t and not account for scr refresh
                key_resp_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_2, 'tStartRefresh')  # time at next scr refresh
                key_resp_2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_2.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_2.getKeys(keyList=['space'], waitRelease=False)
                _key_resp_2_allKeys.extend(theseKeys)
                if len(_key_resp_2_allKeys):
                    key_resp_2.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                    key_resp_2.rt = _key_resp_2_allKeys[-1].rt
                    # a response ends the routine
                    continueRoutine = False
            
            # *circle_L* updates
            if circle_L.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                circle_L.frameNStart = frameN  # exact frame index
                circle_L.tStart = t  # local t and not account for scr refresh
                circle_L.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(circle_L, 'tStartRefresh')  # time at next scr refresh
                circle_L.setAutoDraw(True)
            
            # *circle_D* updates
            if circle_D.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                circle_D.frameNStart = frameN  # exact frame index
                circle_D.tStart = t  # local t and not account for scr refresh
                circle_D.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(circle_D, 'tStartRefresh')  # time at next scr refresh
                circle_D.setAutoDraw(True)
            
            # *circle_D_2* updates
            if circle_D_2.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                circle_D_2.frameNStart = frameN  # exact frame index
                circle_D_2.tStart = t  # local t and not account for scr refresh
                circle_D_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(circle_D_2, 'tStartRefresh')  # time at next scr refresh
                circle_D_2.setAutoDraw(True)
            
            # *Color1_L* updates
            if Color1_L.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                Color1_L.frameNStart = frameN  # exact frame index
                Color1_L.tStart = t  # local t and not account for scr refresh
                Color1_L.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Color1_L, 'tStartRefresh')  # time at next scr refresh
                Color1_L.setAutoDraw(True)
            
            # *Color2_L* updates
            if Color2_L.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                Color2_L.frameNStart = frameN  # exact frame index
                Color2_L.tStart = t  # local t and not account for scr refresh
                Color2_L.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Color2_L, 'tStartRefresh')  # time at next scr refresh
                Color2_L.setAutoDraw(True)
            
            # *Color1_D* updates
            if Color1_D.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                Color1_D.frameNStart = frameN  # exact frame index
                Color1_D.tStart = t  # local t and not account for scr refresh
                Color1_D.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Color1_D, 'tStartRefresh')  # time at next scr refresh
                Color1_D.setAutoDraw(True)
            
            # *Color2_D* updates
            if Color2_D.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                Color2_D.frameNStart = frameN  # exact frame index
                Color2_D.tStart = t  # local t and not account for scr refresh
                Color2_D.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Color2_D, 'tStartRefresh')  # time at next scr refresh
                Color2_D.setAutoDraw(True)
            
            # *Rating_light* updates
            if Rating_light.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Rating_light.frameNStart = frameN  # exact frame index
                Rating_light.tStart = t  # local t and not account for scr refresh
                Rating_light.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Rating_light, 'tStartRefresh')  # time at next scr refresh
                Rating_light.setAutoDraw(True)
            
            # *Rating_dark* updates
            if Rating_dark.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Rating_dark.frameNStart = frameN  # exact frame index
                Rating_dark.tStart = t  # local t and not account for scr refresh
                Rating_dark.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Rating_dark, 'tStartRefresh')  # time at next scr refresh
                Rating_dark.setAutoDraw(True)
            
            # *inner_c_left* updates
            if inner_c_left.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                inner_c_left.frameNStart = frameN  # exact frame index
                inner_c_left.tStart = t  # local t and not account for scr refresh
                inner_c_left.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(inner_c_left, 'tStartRefresh')  # time at next scr refresh
                inner_c_left.setAutoDraw(True)
            
            # *inner_c_right* updates
            if inner_c_right.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                inner_c_right.frameNStart = frameN  # exact frame index
                inner_c_right.tStart = t  # local t and not account for scr refresh
                inner_c_right.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(inner_c_right, 'tStartRefresh')  # time at next scr refresh
                inner_c_right.setAutoDraw(True)
            
            # *center_1* updates
            if center_1.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                center_1.frameNStart = frameN  # exact frame index
                center_1.tStart = t  # local t and not account for scr refresh
                center_1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(center_1, 'tStartRefresh')  # time at next scr refresh
                center_1.setAutoDraw(True)
            
            # *center_2* updates
            if center_2.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                center_2.frameNStart = frameN  # exact frame index
                center_2.tStart = t  # local t and not account for scr refresh
                center_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(center_2, 'tStartRefresh')  # time at next scr refresh
                center_2.setAutoDraw(True)
            
            # *center_2_2* updates
            if center_2_2.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                center_2_2.frameNStart = frameN  # exact frame index
                center_2_2.tStart = t  # local t and not account for scr refresh
                center_2_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(center_2_2, 'tStartRefresh')  # time at next scr refresh
                center_2_2.setAutoDraw(True)
            
            # *triangle1_L* updates
            if triangle1_L.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                triangle1_L.frameNStart = frameN  # exact frame index
                triangle1_L.tStart = t  # local t and not account for scr refresh
                triangle1_L.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(triangle1_L, 'tStartRefresh')  # time at next scr refresh
                triangle1_L.setAutoDraw(True)
            
            # *triangle2_L* updates
            if triangle2_L.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                triangle2_L.frameNStart = frameN  # exact frame index
                triangle2_L.tStart = t  # local t and not account for scr refresh
                triangle2_L.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(triangle2_L, 'tStartRefresh')  # time at next scr refresh
                triangle2_L.setAutoDraw(True)
            
            # *triangle1_D* updates
            if triangle1_D.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                triangle1_D.frameNStart = frameN  # exact frame index
                triangle1_D.tStart = t  # local t and not account for scr refresh
                triangle1_D.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(triangle1_D, 'tStartRefresh')  # time at next scr refresh
                triangle1_D.setAutoDraw(True)
            
            # *triangle2_D* updates
            if triangle2_D.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                triangle2_D.frameNStart = frameN  # exact frame index
                triangle2_D.tStart = t  # local t and not account for scr refresh
                triangle2_D.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(triangle2_D, 'tStartRefresh')  # time at next scr refresh
                triangle2_D.setAutoDraw(True)
            
            # *key_select_light* updates
            waitOnFlip = False
            if key_select_light.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                key_select_light.frameNStart = frameN  # exact frame index
                key_select_light.tStart = t  # local t and not account for scr refresh
                key_select_light.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_select_light, 'tStartRefresh')  # time at next scr refresh
                key_select_light.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_select_light.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_select_light.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_select_light.status == STARTED and not waitOnFlip:
                theseKeys = key_select_light.getKeys(keyList=['q', 'w', 'e'], waitRelease=False)
                _key_select_light_allKeys.extend(theseKeys)
                if len(_key_select_light_allKeys):
                    key_select_light.keys = _key_select_light_allKeys[-1].name  # just the last key pressed
                    key_select_light.rt = _key_select_light_allKeys[-1].rt
            
            # *key_select_dark* updates
            waitOnFlip = False
            if key_select_dark.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                key_select_dark.frameNStart = frameN  # exact frame index
                key_select_dark.tStart = t  # local t and not account for scr refresh
                key_select_dark.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_select_dark, 'tStartRefresh')  # time at next scr refresh
                key_select_dark.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_select_dark.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_select_dark.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_select_dark.status == STARTED and not waitOnFlip:
                theseKeys = key_select_dark.getKeys(keyList=['j', 'k', 'l'], waitRelease=False)
                _key_select_dark_allKeys.extend(theseKeys)
                if len(_key_select_dark_allKeys):
                    key_select_dark.keys = _key_select_dark_allKeys[-1].name  # just the last key pressed
                    key_select_dark.rt = _key_select_dark_allKeys[-1].rt
            
            # check for quit (typically the Esc key)
            if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
                core.quit()
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Color_shift_3AFCComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # -------Ending Routine "Color_shift_3AFC"-------
        for thisComponent in Color_shift_3AFCComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        object_hue.addData('Answer_light', Rating_light.markerPos)
        object_hue.addData('Answer_dark', Rating_dark.markerPos)
        # check responses
        if key_resp_2.keys in ['', [], None]:  # No response was made
            key_resp_2.keys = None
        trials.addData('key_resp_2.keys',key_resp_2.keys)
        if key_resp_2.keys != None:  # we had a response
            trials.addData('key_resp_2.rt', key_resp_2.rt)
        # check responses
        if key_select_light.keys in ['', [], None]:  # No response was made
            key_select_light.keys = None
        trials.addData('key_select_light.keys',key_select_light.keys)
        if key_select_light.keys != None:  # we had a response
            trials.addData('key_select_light.rt', key_select_light.rt)
        # check responses
        if key_select_dark.keys in ['', [], None]:  # No response was made
            key_select_dark.keys = None
        trials.addData('key_select_dark.keys',key_select_dark.keys)
        if key_select_dark.keys != None:  # we had a response
            trials.addData('key_select_dark.rt', key_select_dark.rt)
        # the Routine "Color_shift_3AFC" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
    # completed 3.0 repeats of 'trials'
    
    thisExp.nextEntry()
    
# completed 1.0 repeats of 'object_hue'


# Flip one final time so any remaining win.callOnFlip() 
# and win.timeOnFlip() tasks get executed before quitting
win.flip()

# these shouldn't be strictly necessary (should auto-save)
thisExp.saveAsWideText(filename+'.csv', delim='auto')
thisExp.saveAsPickle(filename)
logging.flush()
# make sure everything is closed down
thisExp.abort()  # or data files will save again on exit
win.close()
core.quit()
