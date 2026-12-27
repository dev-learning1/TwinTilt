import '../styles/base.css';
import '../styles/live.css';
import { LiveOptions } from './domain/LiveOptions';
import { MockTwinSource } from './domain/MockTwinSource';
import { EMPTY_LIVE } from './domain/live';
import { LIVE_URL, MUJOCO_URL } from './domain/mujoco';
import { EMPTY_SIM } from './domain/sim';
import { useMujoco } from './hooks/useMujoco';
import { mount } from './mount';
import { LivePage } from './pages/LivePage';
import { MujocoLivePage } from './pages/MujocoLivePage';
import { RealTwinPage } from './pages/RealTwinPage';

const options = new LiveOptions(location.search);

function RealApp() {
  return <RealTwinPage options={options} {...useMujoco(LIVE_URL, EMPTY_LIVE)} />;
}

/** 다음 상태 요청(0.1초 뒤)에서 결과가 보이므로 응답은 쓰지 않는다. */
const control = (query: Record<string, string>) =>
  void fetch(`${MUJOCO_URL}/control?${new URLSearchParams(query)}`).catch(() => {});

function MujocoApp() {
  return <MujocoLivePage options={options} {...useMujoco(MUJOCO_URL, EMPTY_SIM)} onControl={control} />;
}

const PAGES = {
  real: () => <RealApp />,
  sim: () => <MujocoApp />,
  mock: () => <LivePage options={options} source={new MockTwinSource()} />,
};

mount(PAGES[options.source]());
