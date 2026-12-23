import '../styles/base.css';
import '../styles/live.css';
import { LiveOptions } from './domain/LiveOptions';
import { MockTwinSource } from './domain/MockTwinSource';
import { EMPTY_LIVE } from './domain/live';
import { EMPTY_STATE, LIVE_URL, MUJOCO_URL } from './domain/mujoco';
import { useMujoco } from './hooks/useMujoco';
import { mount } from './mount';
import { LivePage } from './pages/LivePage';
import { MujocoLivePage } from './pages/MujocoLivePage';
import { RealTwinPage } from './pages/RealTwinPage';

const options = new LiveOptions(location.search);

function RealApp() {
  return <RealTwinPage options={options} {...useMujoco(LIVE_URL, EMPTY_LIVE)} />;
}

function MujocoApp() {
  return <MujocoLivePage options={options} {...useMujoco(MUJOCO_URL, EMPTY_STATE)} />;
}

const PAGES = {
  real: () => <RealApp />,
  sim: () => <MujocoApp />,
  mock: () => <LivePage options={options} source={new MockTwinSource()} />,
};

mount(PAGES[options.source]());
