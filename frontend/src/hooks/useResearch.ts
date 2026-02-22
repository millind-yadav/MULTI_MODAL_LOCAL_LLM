// hooks/useResearch.ts — Canvas display state for Deep Research
import { useState, useCallback, useRef } from 'react';
import type { Source, ResearchStep, ResearchDonePayload } from '../types';

export interface ResearchCanvasState {
  canvasOpen:    boolean;
  isResearching: boolean;
  steps:         ResearchStep[];
  content:       string;
  sources:       Source[];
  duration?:     number;
  rounds?:       number;
  messageId:     string | null;
}

const INIT: ResearchCanvasState = {
  canvasOpen:    false,
  isResearching: false,
  steps:         [],
  content:       '',
  sources:       [],
  messageId:     null,
};

export function useResearch() {
  const [state, setState] = useState<ResearchCanvasState>(INIT);

  /** Called when a new research starts — opens canvas and resets state. */
  const startNew = useCallback(() => {
    setState({
      canvasOpen:    true,
      isResearching: true,
      steps:         [],
      content:       '',
      sources:       [],
      duration:      undefined,
      rounds:        undefined,
      messageId:     null,
    });
  }, []);

  /** Append a progress step to the live panel. */
  const addStep = useCallback((step: ResearchStep) => {
    setState(prev => ({ ...prev, steps: [...prev.steps, step] }));
  }, []);

  /** Append a streaming token to the report in the canvas. */
  const appendToken = useCallback((token: string) => {
    setState(prev => ({ ...prev, content: prev.content + token }));
  }, []);

  /** Called when research_done arrives — mark complete and attach sources. */
  const finish = useCallback((done: ResearchDonePayload) => {
    setState(prev => ({
      ...prev,
      isResearching: false,
      sources:       done.sources,
      duration:      done.duration_s,
      rounds:        done.rounds,
      messageId:     done.message_id,
    }));
  }, []);

  /** Open canvas showing a historical research report (from session history). */
  const viewHistorical = useCallback((
    content:   string,
    sources:   Source[],
    messageId: string,
  ) => {
    setState({
      canvasOpen:    true,
      isResearching: false,
      steps:         [],
      content,
      sources,
      duration:      undefined,
      rounds:        undefined,
      messageId,
    });
  }, []);

  const closeCanvas = useCallback(() => {
    setState(prev => ({ ...prev, canvasOpen: false }));
  }, []);

  return {
    ...state,
    startNew,
    addStep,
    appendToken,
    finish,
    viewHistorical,
    closeCanvas,
  };
}
