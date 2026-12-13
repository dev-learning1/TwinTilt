import '../styles/base.css';
import '../styles/history.css';
import { useHistory } from './hooks/useHistory';
import { mount } from './mount';
import { HistoryPage } from './pages/HistoryPage';

function App() {
  return <HistoryPage {...useHistory()} />;
}

mount(<App />);
