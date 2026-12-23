import '../styles/base.css';
import '../styles/live.css';
import { LiveOptions } from './domain/LiveOptions';
import { MockTwinSource } from './domain/MockTwinSource';
import { EMPTY_STATE, MUJOCO_URL } from './domain/mujoco';
import { useMujoco } from './hooks/useMujoco';
import { mount } from './mount';
import { LivePage } from './pages/LivePage';
import { MujocoLivePage } from './pages/MujocoLivePage';

const options = new LiveOptions(location.search);

function MujocoApp() {
  return <MujocoLivePage options={options} {...useMujoco(MUJOCO_URL, EMPTY_STATE)} />;
}

mount(options.source === 'mock' ? <LivePage options={options} source={new MockTwinSource()} /> : <MujocoApp />);
