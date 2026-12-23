import '../styles/base.css';
import '../styles/live.css';
import { REPLAY_URL } from './domain/mujoco';
import { EMPTY_REPLAY } from './domain/replay';
import { useMujoco } from './hooks/useMujoco';
import { useReplayEpisodes } from './hooks/useReplayEpisodes';
import { mount } from './mount';
import { ReplayPage } from './pages/ReplayPage';

/** 다음 상태 요청(0.1초 뒤)에서 결과가 보이므로 응답은 쓰지 않는다. */
const control = (query: Record<string, string>) =>
  void fetch(`${REPLAY_URL}/control?${new URLSearchParams(query)}`).catch(() => {});

function App() {
  return <ReplayPage {...useMujoco(REPLAY_URL, EMPTY_REPLAY)} episodes={useReplayEpisodes()} onControl={control} />;
}

mount(<App />);
